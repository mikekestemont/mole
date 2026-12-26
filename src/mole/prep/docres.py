"""DocRes binarization for ``mole prep --binarize docres``.

DocRes (Zhang et al., "DocRes: A Generalist Model Toward Unifying Document Image
Restoration Tasks", CVPR 2024; https://github.com/ZZZHANG-jx/DocRes) is a Restormer
trained on several restoration tasks. Its binarization task takes the page plus a
three-channel prompt (a modified-Sauvola threshold map, a Sobel gradient and the
modified-Sauvola result) and returns per-pixel ink/background logits. On parchment
it removes grain, stains and dark edges that a local threshold keeps, but on pale or
heavily stained pages it can drop most of the ink: :mod:`mole.prep.binarize` therefore
keeps the Sauvola bitmap for pages where DocRes loses too much ink.

This module reproduces the official inference path (DocRes commit d3e3a18) without
its OpenCV, scikit-image and einops dependencies:

* the network below is DocRes's ``restormer_arch.py`` with the ``einops`` rearranges
  written as reshapes; parameter names are unchanged, so the official weights load;
* the prompt reimplements ``binarization_promptv2`` with scipy (OpenCV's default
  REFLECT_101 border is scipy's ``mirror``; scikit-image's Sauvola pads the same way);
* pages are padded to a multiple of 8 at the top and left (the official
  ``stride_integral``) and the prompt is built on the whole page. The network then runs
  in overlapping tiles of one fixed size with feathered logits, so memory stays bounded
  and accelerators compile a single shape. Tiles must be large: the attention is
  transposed (channel) attention, whose statistics become tile-local.

The weights (``docres.pkl``, 183 MB) are fetched once from the Hugging Face Space the
official README links, checked against a fixed SHA-256, and loaded with
``torch.load(weights_only=True)``. ``MOLE_DOCRES_WEIGHTS`` or ``weights=`` points to a
local copy instead.

Licences: DocRes is MIT (c) 2024 Jiaxin Zhang; Restormer is MIT (c) 2022 Syed Waqas
Zamir and contributors. Both permit this adaptation with the notices kept here.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

WEIGHTS_URL = ("https://huggingface.co/spaces/qubvel-hf/documents-restoration/"
               "resolve/main/checkpoints/docres.pkl")
WEIGHTS_SHA256 = "1d6a89d754fe1e58ffd1865eab0ef3f03344798d39197b2d9a77ce4fbc8c02fd"
WEIGHTS_ENV = "MOLE_DOCRES_WEIGHTS"
DEFAULT_TILE = 1024
DEFAULT_OVERLAP = 128

ARCH = dict(inp_channels=6, out_channels=3, dim=48, num_blocks=[2, 3, 3, 4],
            num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
            bias=False, LayerNorm_type="WithBias", dual_pixel_task=True)


# --------------------------------------------------------------------------- network
def _build_restormer(**kw):
    """DocRes's Restormer (MIT, Zamir et al. 2022; adapted by Zhang 2024), einops-free."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class WithBiasLayerNorm(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.bias = nn.Parameter(torch.zeros(dim))

        def forward(self, x):
            mu = x.mean(-1, keepdim=True)
            sigma = x.var(-1, keepdim=True, unbiased=False)
            return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

    class BiasFreeLayerNorm(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            sigma = x.var(-1, keepdim=True, unbiased=False)
            return x / torch.sqrt(sigma + 1e-5) * self.weight

    class LayerNorm(nn.Module):
        def __init__(self, dim, kind):
            super().__init__()
            self.body = BiasFreeLayerNorm(dim) if kind == "BiasFree" else WithBiasLayerNorm(dim)

        def forward(self, x):
            b, c, h, w = x.shape
            y = self.body(x.flatten(2).transpose(1, 2))           # b (h w) c
            return y.transpose(1, 2).reshape(b, c, h, w)

    class FeedForward(nn.Module):
        def __init__(self, dim, factor, bias):
            super().__init__()
            hidden = int(dim * factor)
            self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
            self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=1, padding=1,
                                    groups=hidden * 2, bias=bias)
            self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

        def forward(self, x):
            x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
            return self.project_out(F.gelu(x1) * x2)

    class Attention(nn.Module):
        def __init__(self, dim, num_heads, bias):
            super().__init__()
            self.num_heads = num_heads
            self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
            self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
            self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1,
                                        groups=dim * 3, bias=bias)
            self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        def forward(self, x):
            b, c, h, w = x.shape
            q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
            heads = lambda t: t.reshape(b, self.num_heads, c // self.num_heads, h * w)  # noqa: E731
            q, k, v = heads(q), heads(k), heads(v)
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
            return self.project_out((attn @ v).reshape(b, c, h, w))

    class TransformerBlock(nn.Module):
        def __init__(self, dim, num_heads, factor, bias, kind):
            super().__init__()
            self.norm1 = LayerNorm(dim, kind)
            self.attn = Attention(dim, num_heads, bias)
            self.norm2 = LayerNorm(dim, kind)
            self.ffn = FeedForward(dim, factor, bias)

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            return x + self.ffn(self.norm2(x))

    class OverlapPatchEmbed(nn.Module):
        def __init__(self, in_c, embed_dim, bias=False):
            super().__init__()
            self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

        def forward(self, x):
            return self.proj(x)

    class Downsample(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.body = nn.Sequential(nn.Conv2d(n, n // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))

        def forward(self, x):
            return self.body(x)

    class Upsample(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.body = nn.Sequential(nn.Conv2d(n, n * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))

        def forward(self, x):
            return self.body(x)

    class Restormer(nn.Module):
        def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(4, 6, 6, 8),
                     num_refinement_blocks=4, heads=(1, 2, 4, 8), ffn_expansion_factor=2.66,
                     bias=False, LayerNorm_type="WithBias", dual_pixel_task=True):  # noqa: N803
            super().__init__()
            blocks = lambda d, h, n: nn.Sequential(*[  # noqa: E731
                TransformerBlock(d, h, ffn_expansion_factor, bias, LayerNorm_type) for _ in range(n)])
            self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
            self.encoder_level1 = blocks(dim, heads[0], num_blocks[0])
            self.down1_2 = Downsample(dim)
            self.encoder_level2 = blocks(dim * 2, heads[1], num_blocks[1])
            self.down2_3 = Downsample(dim * 2)
            self.encoder_level3 = blocks(dim * 4, heads[2], num_blocks[2])
            self.down3_4 = Downsample(dim * 4)
            self.latent = blocks(dim * 8, heads[3], num_blocks[3])
            self.up4_3 = Upsample(dim * 8)
            self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
            self.decoder_level3 = blocks(dim * 4, heads[2], num_blocks[2])
            self.up3_2 = Upsample(dim * 4)
            self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
            self.decoder_level2 = blocks(dim * 2, heads[1], num_blocks[1])
            self.up2_1 = Upsample(dim * 2)
            self.decoder_level1 = blocks(dim * 2, heads[0], num_blocks[0])
            self.refinement = blocks(dim * 2, heads[0], num_refinement_blocks)
            self.dual_pixel_task = dual_pixel_task
            if dual_pixel_task:
                self.skip_conv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
            self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1,
                                    bias=bias)

        def forward(self, x):
            e1_in = self.patch_embed(x)
            e1 = self.encoder_level1(e1_in)
            e2 = self.encoder_level2(self.down1_2(e1))
            e3 = self.encoder_level3(self.down2_3(e2))
            lat = self.latent(self.down3_4(e3))
            d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
            d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
            d1 = self.refinement(self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1)))
            if self.dual_pixel_task:
                d1 = d1 + self.skip_conv(e1_in)
            return self.output(d1)

    return Restormer(**kw)


# --------------------------------------------------------------------------- weights
def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "mole" / "docres"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_path(weights: str | Path | None = None, *, download: bool = True) -> Path:
    """Local path of the verified DocRes weights, fetching them on first use.

    Order: ``weights`` argument, then ``$MOLE_DOCRES_WEIGHTS``, then the cache
    (``~/.cache/mole/docres/docres.pkl``). Every file is checked against
    :data:`WEIGHTS_SHA256` before it is used.
    """
    given = weights or os.environ.get(WEIGHTS_ENV)
    path = Path(given).expanduser() if given else _cache_dir() / "docres.pkl"
    if not path.is_file():
        if given or not download:
            raise FileNotFoundError(f"DocRes weights not found at {path}")
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print(f"[mole] docres: fetching weights (183 MB) from {WEIGHTS_URL}")
        urllib.request.urlretrieve(WEIGHTS_URL, part)  # noqa: S310 - fixed https URL
        if _sha256(part) != WEIGHTS_SHA256:
            part.unlink(missing_ok=True)
            raise RuntimeError("downloaded DocRes weights fail the SHA-256 check; nothing kept")
        part.replace(path)
    elif _sha256(path) != WEIGHTS_SHA256:
        raise RuntimeError(f"DocRes weights at {path} fail the SHA-256 check "
                           f"(expected {WEIGHTS_SHA256[:12]}…)")
    return path


def load_model(weights: str | Path | None = None, device=None):
    """The DocRes network with its official weights, in eval mode, and its device."""
    import torch

    from mole.embed.extract import _pick_device

    model = _build_restormer(**ARCH)
    ck = torch.load(weights_path(weights), map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in ck["model_state"].items()}
    model.load_state_dict(state)
    device = torch.device(device) if device else _pick_device()
    return model.float().eval().to(device), device


# --------------------------------------------------------------------------- prompt
def _sauvola_threshold(gray: np.ndarray, window: int, k: float) -> np.ndarray:
    """scikit-image's ``threshold_sauvola`` for a uint8 page (R = 127.5, mirrored border)."""
    from scipy.ndimage import uniform_filter

    g = gray.astype(np.float64)
    mean = uniform_filter(g, window, mode="mirror")
    sq = uniform_filter(g * g, window, mode="mirror")
    std = np.sqrt(np.clip(sq - mean * mean, 0.0, None))
    return mean * (1.0 + k * (std / 127.5 - 1.0))


def _odd_frac(n: int, frac: float) -> int:
    w = int(frac * n)
    return w + 1 if w % 2 == 0 else w


def prompt(gray: np.ndarray) -> np.ndarray:
    """DocRes's binarization prompt for a uint8 grey page: [threshold, gradient, result].

    The official ``binarization_promptv2`` on a grey page replicated to three
    channels: a two-pass "modified Sauvola" (windows 5 % and 10 % of the short side,
    k = 0.5), its second-pass threshold map, and the mean absolute Sobel gradient.
    """
    from scipy.ndimage import correlate1d

    short = min(gray.shape)
    t1 = _sauvola_threshold(gray, _odd_frac(short, 0.05), 0.5)
    g = gray.astype(np.float64)
    above = g > t1
    c = np.zeros_like(g, dtype=np.float32)
    c[above] = ((g[above] - t1[above]) / (float(gray.max()) - t1[above])).astype(np.float32)
    new_in = (c * np.float32(255.0)).astype(np.uint8)
    t2 = _sauvola_threshold(new_in, _odd_frac(short, 0.10), 0.5)
    result = np.where(new_in > t2, 255, 0).astype(np.uint8)
    thresh = t2.astype(np.uint8)

    g16 = gray.astype(np.int32)
    deriv, smooth = np.array([-1, 0, 1]), np.array([1, 2, 1])
    gx = correlate1d(correlate1d(g16, deriv, axis=1, mode="mirror"), smooth, axis=0, mode="mirror")
    gy = correlate1d(correlate1d(g16, deriv, axis=0, mode="mirror"), smooth, axis=1, mode="mirror")
    ax = np.minimum(np.abs(gx), 255).astype(np.float64)
    ay = np.minimum(np.abs(gy), 255).astype(np.float64)
    hf = np.clip(np.rint(0.5 * ax + 0.5 * ay), 0, 255).astype(np.uint8)
    return np.stack([thresh, hf, result], -1)


# --------------------------------------------------------------------------- inference
def _ramp(n: int, overlap: int) -> np.ndarray:
    w = np.ones(n, np.float32)
    if overlap > 0:
        r = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        w[:overlap] = np.minimum(w[:overlap], r)
        w[-overlap:] = np.minimum(w[-overlap:], r[::-1])
    return w


def _starts(n: int, tile: int, step: int) -> list[int]:
    return [0] if n <= tile else list(range(0, n - tile, step)) + [n - tile]


def binarize_gray(model, device, gray: np.ndarray, *, tile: int = DEFAULT_TILE,
                  overlap: int = DEFAULT_OVERLAP) -> np.ndarray:
    """DocRes bitmap (0 = ink, 255 = background) for a uint8 grey page."""
    import torch

    if tile % 8 or overlap >= tile:
        raise ValueError("tile must be a multiple of 8 and larger than the overlap")
    h0, w0 = gray.shape
    ph, pw = (8 - h0 % 8) % 8, (8 - w0 % 8) % 8
    g = np.pad(gray, ((ph, 0), (pw, 0)), mode="edge")       # official stride_integral
    x = np.concatenate([np.repeat(g[..., None], 3, -1), prompt(g)], -1)
    h_in, w_in = g.shape
    # small pages are padded up to one tile, so every forward pass has the same shape
    x = np.pad(x, ((0, max(0, tile - h_in)), (0, max(0, tile - w_in)), (0, 0)), mode="edge")
    H, W = x.shape[:2]
    logits = np.zeros((2, H, W), np.float32)
    weight = np.zeros((H, W), np.float32)
    wt = np.outer(_ramp(tile, overlap if H > tile else 0), _ramp(tile, overlap if W > tile else 0))
    step = tile - overlap
    with torch.no_grad():
        for y in _starts(H, tile, step):
            for x0 in _starts(W, tile, step):
                patch = x[y:y + tile, x0:x0 + tile].astype(np.float32) / 255.0
                t = torch.from_numpy(patch.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
                out = model(t)[0, :2].float().cpu().numpy()
                logits[:, y:y + tile, x0:x0 + tile] += out * wt
                weight[y:y + tile, x0:x0 + tile] += wt
    logits = logits[:, ph:h_in, pw:w_in] / np.maximum(weight[ph:h_in, pw:w_in], 1e-6)
    return (logits.argmax(0) * 255).astype(np.uint8)       # official: class index * 255


class DocResBinarizer:
    """Loads the network once and binarizes grey pages with it."""

    def __init__(self, weights: str | Path | None = None, device=None, *,
                 tile: int = DEFAULT_TILE, overlap: int = DEFAULT_OVERLAP):
        # A tile needs most of an 11 GB card; without this, fragmentation tips it over.
        # Read when CUDA starts, so it has to be set before the first model is loaded.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self.model, self.device = load_model(weights, device)
        self.tile, self.overlap = tile, overlap

    def __call__(self, gray: np.ndarray) -> np.ndarray:
        return binarize_gray(self.model, self.device, gray, tile=self.tile, overlap=self.overlap)
