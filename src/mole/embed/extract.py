"""Embedding extraction driver.

Loads a versioned checkpoint's **teacher** weights into the canonical
:class:`mole.selfsup.vit.VisionTransformer` (never a re-implemented ViT — that was
the original ``extract_embeddings.py`` divergence bug), samples zone-aware patch
windows from each page, resizes each window to ``model_size`` **deterministically**
(no train-time random-resized-crop, no raw-256 + pos-embed interpolation — the
Phase-2 resolution decision), runs the backbone, pools (mean/cls/vlad/patches),
and writes ``.npy``/parquet plus a sidecar mapping (image path -> row) stamped
with the producing model ID and embedding dim — so a FAISS index can be built on
top later.

Warns loudly if the output directory already contains embeddings from a
different model version (mixed-version indexes are the failure mode the lineage
stamping exists to prevent).
"""

from __future__ import annotations

import datetime as _dt
import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from mole.config import config_hash
from mole.data.datasets import IMAGE_EXTENSIONS
from mole.data.patches import Window, load_rgb, window_coords
from mole.data.zones import find_zones, load_zones
from mole.embed import vlad as _vlad
from mole.embed.pooling import Pooling, patch_descriptors, pool_window
from mole.progress import track

def _as_bool(v):
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


# data.* keys that --set-style overrides may change at embed time. window_size /
# use_zones / invert still default from the checkpoint; overlap does not (below).
_OVERRIDABLE = {"window_size": int, "overlap": float, "use_zones": _as_bool,
                "invert": _as_bool, "batch_size": int}

# Inference (embed / codebook) uses non-overlapping windows by default. Training
# often keeps overlap=0.5 for denser SSL crops; inheriting that at embed time
# roughly doubles the window count for little retrieval gain. Override with
# ``--set overlap=0.5`` to match training geometry.
_INFERENCE_OVERLAP = 0.0


# --------------------------------------------------------------------- backbone
def load_backbone(checkpoint: str | Path, map_location: str = "cpu"):
    """Load a checkpoint's teacher ViT for inference.

    Returns ``(model, meta)`` where ``model`` is an eval-mode, grad-free
    :class:`VisionTransformer` carrying the teacher weights, and ``meta`` records
    the model ID, embedding dim, and the geometry needed to reproduce the
    training window/resize contract.
    """
    import torch

    from mole.selfsup.checkpoint import normalize_checkpoint
    from mole.selfsup.vit import build_vit

    raw = torch.load(checkpoint, map_location=map_location, weights_only=False)
    norm = normalize_checkpoint(raw)  # accepts mole or foreign (original AttMask/iBOT)
    cfg = norm["config"]
    m, d = cfg["model"], cfg["data"]
    step = norm["global_step"]
    chash = config_hash(cfg)

    from mole.selfsup.checkpoint import filtered_load

    model = build_vit(m["arch"], patch_size=m["patch_size"], return_all_tokens=True,
                      num_class_tokens=m["num_class_tokens"])
    r = filtered_load(model, norm["backbone"])
    # Only inference-irrelevant gaps are tolerated (a stray masked_embed the eval
    # model doesn't build); a real missing/mismatched weight is a hard error.
    bad = [k for k in r["missing"] + r["shape_mismatch"] if not k.startswith("masked_embed")]
    if bad:
        raise RuntimeError(f"checkpoint does not fit a {m['arch']} backbone — "
                           f"missing/mismatched: {bad[:6]}" + (" ..." if len(bad) > 6 else ""))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(map_location)

    meta = {
        "model_id": f"{m['arch']}@{chash[:8]}+step{step}",
        "config_hash": chash,
        "global_step": step,
        "arch": m["arch"],
        "patch_size": m["patch_size"],
        "num_class_tokens": m["num_class_tokens"],
        "embed_dim": int(model.embed_dim),
        "model_size": int(d["model_size"]),
        "window_size": int(d["window_size"]),
        "overlap": float(d["overlap"]),
        "use_zones": bool(d["use_zones"]),
        "invert": bool(d.get("invert", False)),
        "checkpoint": str(checkpoint),
        "source": "foreign-import" if norm["foreign"] else "mole",
    }
    return model, meta


# ------------------------------------------------------------------ page index
def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


class PageEntry(NamedTuple):
    """One indexed page: its path, its window grid, and the text zone they came from.

    The zone travels with the entry because scale normalization has to recompute
    the grid on a resampled page, and the bbox must be carried along with it.
    """

    path: Path
    windows: list[Window]
    zone: tuple[int, int, int, int] | None = None


def _page_index(input_dir: Path, window_size: int, overlap: float,
                use_zones: bool) -> list[PageEntry]:
    """Per-page window locations, zone-restricted, mirroring PatchWindowDataset.

    Auto-discovers ``zones.json`` (like training) and computes windows from image
    sizes alone; pixels are only touched later during extraction.
    """
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    Image.MAX_IMAGE_PIXELS = None       # trusted local scans can exceed PIL's ~179MP bomb limit
    folders = ([input_dir] + [p for p in sorted(input_dir.iterdir()) if p.is_dir()]
               if input_dir.is_dir() else [])
    pages: list[PageEntry] = []
    for folder in folders:
        images = _list_images(folder)
        if not images:
            continue
        zpath = find_zones(folder) if use_zones else None
        manifest = load_zones(zpath) if zpath else None
        for img in images:
            bbox = manifest.bbox_for(img.name) if manifest else None
            size = manifest.images[img.name].size if (manifest and img.name in manifest.images) else None
            if not size:
                size = Image.open(img).size
            wins = window_coords(size[0], size[1], window_size, overlap, bbox)
            pages.append(PageEntry(img, wins, bbox))
    if not pages:
        raise FileNotFoundError(f"No images/windows found under {input_dir!r}")
    return pages


# --------------------------------------------------------------- scale normalize
def codebook_module_target(codebook_from: str | Path | None) -> float | None:
    """The script module a codebook's vocabulary was fitted at, if it declares one.

    ``mole codebook --scale-target`` writes it into the ``<codebook>.json``
    provenance sidecar precisely so it travels with the codebook: the centroids
    only mean what they meant if the pages encoded against them are sampled at
    the same script scale. (``word_height_target`` is accepted as an alias — the
    name the original plan used.)
    """
    prov = _codebook_provenance(codebook_from)
    target = prov.get("script_module_target", prov.get("word_height_target"))
    return float(target) if target else None


def _codebook_provenance(codebook_from: str | Path | None) -> dict:
    """The codebook's ``.json`` sidecar, or ``{}`` if it has none that can be read."""
    if codebook_from is None:
        return {}
    sidecar = Path(str(codebook_from) + ".json")
    if not sidecar.is_file():
        return {}
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _scale_method(given: str | None, prov: dict | None, inherited: bool) -> str:
    """How to measure the script module: a target only means something in its own unit.

    An explicit method wins. A target inherited from a codebook brings the method it
    was measured with (sidecars from before methods were recorded: ``profile``).
    Otherwise it is the default.
    """
    from mole.prep.scale import DEFAULT_METHOD, LEGACY_METHOD

    if given:
        return given
    return (prov or {}).get("scale_method", LEGACY_METHOD) if inherited else DEFAULT_METHOD


def _merged_scale_manifest(dirs: Sequence[Path], method: str):
    """Union of these folders' ``scale.json`` manifests that were measured with ``method``.

    Page names are unique. A manifest from another method is in another unit, so its
    pages are measured again.
    """
    from mole.prep.scale import LEGACY_METHOD, ScaleManifest, find_scale, load_scale

    merged = None
    for d in dirs:
        path = find_scale(d)
        if path is None:
            continue
        found = load_scale(path)
        recorded = found.meta.get("method", LEGACY_METHOD)
        if recorded != method:
            print(f"[mole] scale: {d.name}/scale.json was measured with {recorded!r}, this "
                  f"run uses {method!r}: measuring its pages again")
            continue
        if merged is None:
            merged = ScaleManifest(meta=dict(found.meta))
        merged.images.update(found.images)
    return merged


def _resolve_scaler(input_dirs: Sequence[Path], *, codebook_from=None,
                    scale_normalize: bool | None, target_module: float | None,
                    scale_method: str | None = None):
    """Build the :class:`PageScaler` for this run, or ``None`` if not normalizing.

    Off unless a target exists: an explicit ``target_module``, or one carried by
    the codebook. ``scale_normalize=False`` disables it even then;
    ``scale_normalize=True`` demands a target rather than silently doing nothing.
    Pages already normalized in prep cost nothing here — their ``scale.json``
    supplies the measurement and the residual factor comes out at ~1.
    """
    from mole.prep.scale import PageScaler

    if scale_normalize is False:
        return None, None
    target = float(target_module) if target_module else codebook_module_target(codebook_from)
    if not target:
        if scale_normalize:
            raise ValueError(
                "--scale-normalize needs a target script module: pass --target-module PX, "
                "or use a --codebook-from whose .json provenance records one "
                "(fit it with `mole codebook --scale-target auto`).")
        return None, None
    method = _scale_method(scale_method, _codebook_provenance(codebook_from),
                           inherited=not target_module)
    scaler = PageScaler(target, method=method,
                        manifest=_merged_scale_manifest(input_dirs, method))
    return scaler, target


def _fit_scale_target(dirs: Sequence[Path], scale_target: str | float | None,
                      scale_method: str):
    """Resolve ``mole codebook --scale-target`` into ``(target, scaler_or_None)``."""
    from mole.prep.scale import PageScaler, corpus_target

    if scale_target in (None, "", "none"):
        return None, None
    if str(scale_target).strip().lower() == "auto":
        # The fit corpus IS the reference scale, so measure it and resample nothing.
        # A folder normalized in prep answers from its scale.json, for free.
        target, scans = corpus_target(dirs, method=scale_method)
        if not target:
            raise RuntimeError("could not measure a script module on the fit corpus; "
                               "pass --scale-target PX explicitly")
        for s in scans:
            print(f"[mole] scale: {Path(s.directory).name} module median "
                  f"{s.median:.1f}px (IQR/median {s.spread:.2f}, {s.n_measured} pages, "
                  f"{s.n_failed} unmeasurable)")
        print(f"[mole] scale: codebook vocabulary pinned to a {target:.1f}px module")
        return target, None
    target = float(scale_target)
    print(f"[mole] scale: fitting at a {target:.1f}px module (pages resampled on the fly)")
    return target, PageScaler(target, method=scale_method,
                              manifest=_merged_scale_manifest(dirs, scale_method))


def _rescale_page(scaler, page, entry: PageEntry, settings: dict) -> tuple:
    """Resample a page to the target module and re-tile it. Returns ``(page, windows)``."""
    from mole.prep.scale import scaled_zone

    result = scaler.rescale(page, name=entry.path.name, zone=entry.zone)
    if not result.changed:
        return page, entry.windows
    page = result.image
    zone = scaled_zone(entry.zone, result.factor)
    return page, window_coords(page.size[0], page.size[1], settings["window_size"],
                               settings["overlap"], zone)


# ------------------------------------------------------------------- transform
def _build_transform(model_size: int):
    """Deterministic window -> model_size resize (BICUBIC) + ToTensor [0,1].

    Matches training's tensor contract (ToTensor, no ImageNet normalisation) but
    replaces the random-resized-crop with a plain deterministic resize.
    """
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    return transforms.Compose([
        transforms.Resize((model_size, model_size), interpolation=InterpolationMode.BICUBIC,
                           antialias=True),
        transforms.ToTensor(),
    ])


# --------------------------------------------------------------------- extract
def _page_tokens(model, crops, device, batch_size: int):
    """Run the backbone over a page's window crops -> token batch ``[W, seq, dim]``."""
    import torch

    outs = []
    for i in range(0, len(crops), batch_size):
        batch = torch.stack(crops[i:i + batch_size]).to(device)
        with torch.no_grad():
            tok = model(batch, return_attention=False, return_all_tokens=True)
        outs.append(tok.cpu())
    return torch.cat(outs, dim=0)


def _foreground_mask(crops, patch_size: int, threshold: float, method: str = "intensity"):
    """Per-patch foreground mask, aligned with :func:`patch_descriptors` order.

    ``intensity`` — legacy rule inherited from ``attmask/extract_embeddings.py``. That
    script is of unclear provenance (it carries no trace of Raven et al. and is most
    likely a local derivation, NOT their code), so it is kept only for reproducing old
    runs::

        pooled = avg_pool2d(patches_tensor[:, 0:1], patch_size)
        foreground_mask = pooled < (1.0 - threshold)          # threshold=0.02

    i.e. keep patches whose mean intensity is below ``1 - threshold``. It counts DARK
    pixels as foreground throughout (``np.sum(patch < 255)`` at window level), so it
    assumes black-ink-on-white. Consequently it is useless on parchment (background
    sits well below white, so nothing is dropped) and backwards on white-on-black
    (it would keep the background and drop the ink) — which is how Historical-WI is
    distributed and how Raven et al. trained (foreground = 1, eq. 2 of the paper).

    ``raven`` — the rule as stated in the PAPER (Raven, Matei & Fink, ICDAR 2024,
    arXiv:2409.00751): keep patch tokens whose FOREGROUND-PIXEL FRACTION is at least
    ``threshold``, with ``t_fg = 10`` foreground *pixels* per patch token (10/256 = 3.9%
    for ViT/16 — not to be confused with the paper's separate 2.5% *window* rule, see
    :func:`_window_foreground_mask`). On binarized input the per-patch mean is that
    fraction once the ink tone is known. Ink polarity is auto-detected per page as the
    minority tone (a page is never mostly ink), so unlike ``intensity`` this works on
    white-on-black and black-on-white alike. NB windows are bicubic-resized to
    ``model_size`` before this runs, so pixels are not strictly 0/1 and the mean is an
    area-averaged fraction rather than a discrete count — well preserved by the resize,
    but not a literal pixel tally.

    ``contrast`` — mole's own: keep patches whose local std exceeds ``threshold``. Text
    is high-variance strokes, blank ground is smooth. Polarity-invariant
    (``std(x) == std(1-x)``) and background-colour-agnostic, so it is the tool for
    parchment / colour photos, where pixel counting cannot work.

    EMPIRICAL NOTE (HWI, raven checkpoint): the choice barely matters. ``contrast`` and
    ``raven`` gave train mAP 0.8883 vs 0.8896 — a 0.0013 spread. Foreground selection is
    not the lever for the residual gap to the paper's numbers.
    """
    import torch

    from mole.data.patches import patch_contrast_mask

    x = torch.stack(crops)                                     # [W, C, S, S] in [0,1]
    if method == "contrast":                                   # polarity-invariant (shared helper)
        return patch_contrast_mask(x, patch_size, threshold)   # keep inked (high local std) patches
    if method not in ("intensity", "raven"):
        raise ValueError(
            f"foreground method must be 'raven', 'contrast' or 'intensity', got {method!r}")
    g = x[:, 0:1]
    mean = torch.nn.functional.avg_pool2d(g, patch_size).squeeze(1).reshape(x.shape[0], -1)
    if method == "raven":
        ink_is_bright = g.mean().item() < 0.5                  # ink = the minority tone
        frac = mean if ink_is_bright else (1.0 - mean)         # fraction of foreground pixels
        return frac >= threshold                               # PAPER: t_fg = 10 px (10/256)
    return mean < (1.0 - threshold)                            # keep non-white patches


def _mean_pool(desc: np.ndarray, with_std: bool, embed_dim: int) -> np.ndarray:
    """Codebook-free page vector from a page's foreground patch descriptors.

    ``mean``: L2-normalised mean of the tokens (``embed_dim``). ``meanstd``: the mean
    concatenated with the per-dimension std — a cheap second-order descriptor that
    keeps some of the token *distribution* VLAD encodes (``2*embed_dim``). Mean and
    std blocks are L2-normalised separately so the std contributes regardless of its
    raw magnitude. Both are fully incremental — no codebook, no cross-page fit.
    """
    if len(desc) == 0:
        return np.zeros(embed_dim * (2 if with_std else 1), dtype=np.float32)
    mu = desc.mean(0)
    mu = mu / max(float(np.linalg.norm(mu)), 1e-12)
    if not with_std:
        return mu.astype(np.float32)
    sd = desc.std(0)
    sd = sd / max(float(np.linalg.norm(sd)), 1e-12)
    return np.concatenate([mu, sd]).astype(np.float32)


def _cov_pool(desc: np.ndarray, embed_dim: int) -> np.ndarray:
    """Second-order (bilinear) page descriptor: flattened upper triangle of the token
    second-moment matrix, signed-square-rooted and L2-normalised.

    ``G = XᵀX / n`` captures cross-dimensional structure — the *shape* of the token
    cloud — that mean/meanstd (marginal only) miss, and it is codebook-free. Off-
    diagonal entries are scaled by ``√2`` so the flattened vector's inner product
    equals the full matrix's Frobenius inner product; the signed square root is the
    'improved bilinear pooling' burst-normalisation. Length is ``d(d+1)/2`` (73,920
    for d=384) — reduce with ``--whiten-dim`` for a scalable descriptor. Unimodal, so
    expected between mean and (multimodal) VLAD.
    """
    out_dim = embed_dim * (embed_dim + 1) // 2
    if len(desc) == 0:
        return np.zeros(out_dim, dtype=np.float32)
    g = (desc.T @ desc) / len(desc)                     # [d, d] second moment
    g = np.sign(g) * np.sqrt(np.abs(g))                 # signed sqrt (burst norm)
    iu = np.triu_indices(embed_dim)
    v = g[iu].astype(np.float32)
    v[iu[0] != iu[1]] *= np.float32(np.sqrt(2.0))       # off-diagonals: preserve Frobenius norm
    return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)


def _fixed_vector_dim(pooling, embed_dim: int, num_class_tokens: int) -> int:
    """Output dim of the one-vector-per-page poolings (for the all-blank-page case)."""
    if pooling is Pooling.CLS:
        return embed_dim * num_class_tokens
    if pooling is Pooling.MEANSTD:
        return embed_dim * 2
    if pooling is Pooling.COV:
        return embed_dim * (embed_dim + 1) // 2
    return embed_dim                                    # MEAN


def _window_foreground_mask(crops, threshold: float, method: str = "raven"):
    """Raven's inference-time WINDOW pre-filter, applied to the crops *before* the ViT,
    so discarded windows cost no forward pass ("to save computation", per the paper).

    The paper says keep windows with **>2.5%** foreground pixels. The legacy
    ``attmask/extract_embeddings.py`` (provenance unclear, likely not Raven et al.'s
    code) uses **>=2%**::

        foreground_ratio = np.sum(patch < 255) / (patch_size * patch_size)
        if foreground_ratio >= foreground_threshold:   # default 0.02

    Note its ``patch < 255`` counts DARK pixels as foreground, i.e. black-ink-on-white.
    Here polarity is instead auto-detected once per page (the minority tone is ink), so
    either convention works; each window's foreground fraction is then its own mean.
    This threshold is separate from the per-patch rule (the paper's ``t_fg = 10`` px) —
    they are not interchangeable.

    Returns a bool tensor ``[n_windows]``. ``contrast`` uses per-window std instead,
    for non-binarized input where pixel counting is meaningless.
    """
    import torch

    x = torch.stack(crops)                                     # [W, C, S, S] in [0,1]
    g = x[:, 0:1]
    if method == "contrast":
        return g.reshape(g.shape[0], -1).std(dim=1) > threshold
    frac = g.reshape(g.shape[0], -1).mean(dim=1)
    if method == "raven":
        if g.mean().item() >= 0.5:                             # dark ink on light ground
            frac = 1.0 - frac
        return frac > threshold                                # PAPER: > 2.5% foreground
    if method != "intensity":
        raise ValueError(
            f"foreground method must be 'raven', 'contrast' or 'intensity', got {method!r}")
    return frac < (1.0 - threshold)                            # legacy: keep non-white windows


def _load_head(head_path: str | Path, model_id: str):
    """Load a trained Tier-1 projection head for embed-time application.

    Returns ``(project, out_dim, head_id)``. ``project`` maps a foreground
    patch-descriptor block ``[n, in_dim]`` to ``[n, out_dim]``. Enforces that the
    head was trained against THIS backbone (a head is only valid on its base
    model). Only the linear (v0) head is supported here: a linear map commutes
    with the fg-token mean used in training, so applying it per patch token and
    pooling as usual matches train-time semantics. The MLP head (v1) pools at
    window granularity and is Phase 4.
    """
    import hashlib

    import torch

    blob = torch.load(head_path, map_location="cpu", weights_only=False)
    base = blob.get("base_model_id")
    if base is not None and base != model_id:
        raise ValueError(
            f"--head was trained on {base!r} but this checkpoint is {model_id!r}; "
            "a head is only valid on the backbone it was trained against")
    if blob.get("kind") != "linear":
        raise NotImplementedError(
            f"--head kind={blob.get('kind')!r}: only the linear (v0) head applies at "
            "embed time; the MLP head (v1) pools at window granularity (Phase 4)")
    sd = blob["state_dict"]
    W = sd["weight"].numpy().astype(np.float32)            # [out, in]
    b = (sd["bias"].numpy().astype(np.float32) if "bias" in sd
         else np.zeros(W.shape[0], np.float32))
    out_dim = int(W.shape[0])
    head_id = hashlib.sha256(Path(head_path).read_bytes()).hexdigest()[:8] + "+" + str(model_id)

    def project(desc: np.ndarray) -> np.ndarray:
        if len(desc) == 0:
            return desc.reshape(0, out_dim)
        return (desc @ W.T + b).astype(np.float32)

    return project, out_dim, head_id


class _Reservoir:
    """Fixed-memory uniform sample of a descriptor stream (Vitter's Algorithm R).

    The corpus codebook has to be fitted over descriptors that do not fit in RAM:
    5 charter archives are ~17.8M x 384 float32 = ~27 GB, and ``_assemble`` would
    hold that twice (the per-page list plus its ``vstack``). A reservoir keeps a
    uniform sample of exactly ``capacity`` descriptors while the stream is consumed,
    so peak memory is ``capacity * dim * 4`` bytes REGARDLESS of corpus size — the
    property the growing index needs.

    Every retained descriptor is uniformly sampled from all descriptors seen, so the
    fit is unbiased across archives without any per-archive quota. (Blocks are applied
    vectorised; when two items in one block draw the same slot the later write wins,
    which leaves the sample uniform.)
    """

    def __init__(self, capacity: int, dim: int, seed: int = 0):
        self.capacity = int(capacity)
        self.buf = np.empty((self.capacity, dim), dtype=np.float32)
        self.filled = 0
        self.seen = 0
        self._rng = np.random.default_rng(seed)

    def add(self, block: np.ndarray) -> None:
        if block.size == 0:
            return
        if self.filled < self.capacity:                  # phase 1: fill the reservoir
            take = min(len(block), self.capacity - self.filled)
            self.buf[self.filled:self.filled + take] = block[:take]
            self.filled += take
            self.seen += take
            block = block[take:]
            if len(block) == 0:
                return
        idx = self.seen + np.arange(len(block))           # phase 2: replace with p=cap/(i+1)
        slot = self._rng.integers(0, idx + 1)
        hit = slot < self.capacity
        if hit.any():
            self.buf[slot[hit]] = block[hit]
        self.seen += len(block)

    @property
    def sample(self) -> np.ndarray:
        return self.buf[:self.filled]


def fit_corpus_codebook(checkpoint: str | Path, input_dirs: Sequence[str | Path],
                        out: str | Path, *, clusters: int = 100,
                        max_descriptors: int = 4_000_000,
                        overrides: list[str] | None = None, batch_size: int = 32,
                        seed: int = 0, device: str | None = None,
                        head: str | Path | None = None,
                        foreground: bool = True, foreground_threshold: float | None = None,
                        foreground_method: str = "contrast",
                        window_foreground: bool = False,
                        window_foreground_threshold: float = 0.025,
                        invert: bool | None = None,
                        scale_target: str | float | None = None,
                        scale_method: str | None = None,
                        adapt_from: str | Path | None = None,
                        adapt_min_assigned: int = 50,
                        kmeans_batch_size: int = _vlad.KMEANS_BATCH_SIZE_DEFAULT,
                        kmeans_n_init: int = _vlad.KMEANS_N_INIT_DEFAULT) -> dict:
    """Fit ONE VLAD codebook over several datasets, in bounded memory.

    This is the index primitive: fit a codebook once over a pooled corpus, freeze it,
    then encode every archive against it with ``mole embed --codebook-from`` so all
    archives share one comparable space and new documents can be added incrementally.

    Descriptors are streamed page by page into a :class:`_Reservoir`, so RAM is capped
    by ``max_descriptors`` instead of by corpus size. Geometry/foreground/invert are
    resolved exactly as in :func:`embed`, so a codebook cannot drift from the
    descriptors it will be applied to. Writes ``out`` (the ``[K, dim]`` codebook) plus
    ``<out>.json`` recording the provenance a frozen production codebook needs.

    ``scale_target`` records — and thereby fixes — the **script module** this
    vocabulary is defined at (:mod:`mole.prep.scale`), so ``mole embed
    --codebook-from`` can bring any other corpus to the same scale:

    * ``"auto"``: measure this fit corpus's own median module and record it. The
      pages are the reference, so nothing is resampled.
    * a number: resample the fit pages to that module first, then record it.
    * ``None`` (default): record nothing, change nothing.

    ``adapt_from`` switches this from *fitting* to **vocabulary adaptation** (see
    :func:`mole.embed.vlad.adapt_codebook`): load that frozen codebook and, instead
    of running k-means, move each of its centres to the mean of THESE datasets'
    descriptors in its cell. ``clusters`` is then taken from the frozen codebook, and
    its recorded ``script_module_target`` is inherited unless ``scale_target``
    overrides it — so the target corpus is scanned at the scale the vocabulary lives
    at. Cells with < ``adapt_min_assigned`` target descriptors keep their frozen
    centre.
    """
    import torch

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d) for d in input_dirs]
    if not dirs:
        raise ValueError("fit_corpus_codebook needs at least one dataset directory")

    # Vocabulary adaptation: load the frozen parent codebook + its provenance up
    # front. K comes from it, and its script scale is inherited so the descriptors
    # we gather to move the centres are sampled where the vocabulary was defined.
    parent_codebook = parent_prov = None
    if adapt_from is not None:
        parent_codebook = np.load(adapt_from).astype(np.float32)
        clusters = int(parent_codebook.shape[0])
        sidecar = Path(str(adapt_from) + ".json")
        if sidecar.is_file():
            try:
                parent_prov = json.loads(sidecar.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                parent_prov = None
        if scale_target in (None, "", "none") and parent_prov:
            inherited = parent_prov.get("script_module_target")
            if inherited:
                scale_target = float(inherited)
                scale_method = _scale_method(scale_method, parent_prov, inherited=True)
                print(f"[mole] adapt: inheriting the parent's {inherited}px script module")

    dev = torch.device(device) if device else _pick_device()
    model, meta = load_backbone(checkpoint, map_location=str(dev))

    if foreground_threshold is None:
        if foreground_method == "raven":
            foreground_threshold = 10.0 / float(meta["patch_size"] ** 2)
        else:
            foreground_threshold = 0.05 if foreground_method == "contrast" else 0.02

    project_head, head_id = None, None
    pool_dim = meta["embed_dim"]
    if head is not None:
        project_head, pool_dim, head_id = _load_head(head, meta["model_id"])

    settings = {"window_size": meta["window_size"], "overlap": _INFERENCE_OVERLAP,
                "use_zones": meta["use_zones"], "invert": meta.get("invert", False),
                "batch_size": batch_size}
    if invert is not None:
        settings["invert"] = invert
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"--set expects key=value, got {ov!r}")
        key, raw = ov.split("=", 1)
        key = key.strip().removeprefix("data.")
        if key not in _OVERRIDABLE:
            raise KeyError(f"embed override {key!r} not in {sorted(_OVERRIDABLE)}")
        settings[key] = _OVERRIDABLE[key](raw)

    pages: list[PageEntry] = []
    per_dataset: dict[str, int] = {}
    for d in dirs:
        p = _page_index(d, settings["window_size"], settings["overlap"], settings["use_zones"])
        per_dataset[d.name] = len(p)
        pages.extend(p)

    scale_method = _scale_method(scale_method, None, inherited=False)
    module_target, scaler = _fit_scale_target(dirs, scale_target, scale_method)

    transform = _build_transform(meta["model_size"])
    nct = meta["num_class_tokens"]
    reservoir = _Reservoir(max_descriptors, pool_dim, seed=seed)

    fg_note = (f" foreground[{foreground_method}>{foreground_threshold:g}]" if foreground else "")
    inv_note = " inverted" if settings["invert"] else ""
    cap_gb = max_descriptors * pool_dim * 4 / 1e9
    print(f"[mole] codebook fit: model={meta['model_id']} dim={pool_dim}{fg_note}{inv_note} "
          f"device={dev} | {len(pages)} pages from {len(dirs)} dataset(s)")
    print(f"[mole] reservoir cap {max_descriptors:,} descriptors (~{cap_gb:.1f} GB peak)")

    for entry in track(pages, "Scanning pages", unit="page"):
        img, wins = entry.path, entry.windows
        page = load_rgb(img, invert=settings["invert"])
        if scaler is not None:
            page, wins = _rescale_page(scaler, page, entry, settings)
        crops = [transform(page.crop((w.x, w.y, w.x + w.size, w.y + w.size))) for w in wins]
        if window_foreground and crops:
            keep_win = _window_foreground_mask(crops, window_foreground_threshold,
                                               method=foreground_method)
            crops = [c for c, k in zip(crops, keep_win.tolist()) if k]
        if not crops:
            continue
        tokens = _page_tokens(model, crops, dev, settings["batch_size"])
        patches = patch_descriptors(tokens, nct)
        if foreground:
            keep = _foreground_mask(crops, meta["patch_size"], foreground_threshold,
                                    method=foreground_method)
            desc = patches[keep].reshape(-1, meta["embed_dim"]).numpy().astype(np.float32)
        else:
            desc = patches.reshape(-1, meta["embed_dim"]).numpy().astype(np.float32)
        if project_head is not None:
            desc = project_head(desc)
        reservoir.add(desc)

    if reservoir.filled == 0:
        raise RuntimeError(f"no foreground descriptors found under {[str(d) for d in dirs]}")

    import time

    adapt_counts = None
    if parent_codebook is not None:
        if parent_codebook.shape[1] != pool_dim:
            raise ValueError(
                f"--adapt-from codebook is {parent_codebook.shape[1]}-dim but these "
                f"descriptors are {pool_dim}-dim (check --head / foreground / geometry "
                f"match the frozen codebook)")
        print(f"[mole] VLAD: adapting {clusters}-cluster vocabulary from {adapt_from} on "
              f"{reservoir.filled:,} of {reservoir.seen:,} target descriptors "
              f"(min {adapt_min_assigned}/cell)…", flush=True)
        t0 = time.perf_counter()
        codebook, adapt_counts = _vlad.adapt_codebook(
            parent_codebook, reservoir.sample, min_assigned=adapt_min_assigned)
        moved = int((adapt_counts >= adapt_min_assigned).sum())
        print(f"[mole] VLAD: adapted {moved}/{clusters} centres in "
              f"{time.perf_counter() - t0:.1f}s ({clusters - moved} kept frozen: too few "
              f"target descriptors)", flush=True)
    else:
        print(f"[mole] VLAD: fitting {clusters}-cluster codebook on {reservoir.filled:,} of "
              f"{reservoir.seen:,} descriptors (seed {seed}, k-means batch "
              f"{kmeans_batch_size:,}, n_init {kmeans_n_init})…", flush=True)
        t0 = time.perf_counter()
        codebook = _vlad.fit_codebook(reservoir.sample, n_clusters=clusters, seed=seed,
                                      batch_size=kmeans_batch_size, n_init=kmeans_n_init)
        print(f"[mole] VLAD: codebook ready in {time.perf_counter() - t0:.1f}s", flush=True)

    np.save(out, codebook)
    provenance = {
        "codebook": str(out), "clusters": int(codebook.shape[0]), "dim": int(codebook.shape[1]),
        "model_id": meta["model_id"], "checkpoint": str(checkpoint),
        "datasets": [str(d) for d in dirs], "pages_per_dataset": per_dataset,
        "n_pages": len(pages), "descriptors_seen": int(reservoir.seen),
        "descriptors_sampled": int(reservoir.filled), "max_descriptors": int(max_descriptors),
        "kmeans_batch_size": int(kmeans_batch_size), "kmeans_n_init": int(kmeans_n_init),
        "seed": seed, "geometry": {k: settings[k] for k in ("window_size", "overlap", "use_zones")},
        "invert": bool(settings["invert"]),
        "foreground": bool(foreground), "foreground_method": foreground_method,
        "foreground_threshold": float(foreground_threshold),
        "window_foreground": bool(window_foreground),
        "head": str(head) if head else None, "head_id": head_id,
    }
    if adapt_counts is not None:                     # vocabulary adaptation, not a fresh fit
        moved = int((adapt_counts >= adapt_min_assigned).sum())
        provenance["adapted_from"] = str(adapt_from)
        provenance["adapt_min_assigned"] = int(adapt_min_assigned)
        provenance["adapted_centres"] = moved
        provenance["kept_frozen_centres"] = int(clusters - moved)
        provenance["min_cell_count"] = int(adapt_counts.min())
        provenance["median_cell_count"] = int(np.median(adapt_counts))
        if parent_prov and parent_prov.get("model_id") not in (None, meta["model_id"]):
            print(f"[mole] WARNING: parent codebook was fit with model "
                  f"{parent_prov.get('model_id')} but adapting with {meta['model_id']} — "
                  f"the vocabulary is only meaningful on its own backbone", flush=True)
    if module_target:
        provenance["script_module_target"] = round(float(module_target), 2)
        provenance["scale_method"] = scale_method
        if scaler is not None:
            provenance["scale_applied"] = scaler.summary()
    Path(str(out) + ".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def embed(checkpoint: str | Path, input_dir: str | Path, output: str | Path,
          pooling: Pooling | str = Pooling.VLAD, whiten: bool = False,
          head: str | Path | None = None,
          overrides: list[str] | None = None, *, batch_size: int = 32,
          vlad_clusters: int = 100, vlad_max_descriptors: int = 0,
          kmeans_batch_size: int = _vlad.KMEANS_BATCH_SIZE_DEFAULT,
          kmeans_n_init: int = _vlad.KMEANS_N_INIT_DEFAULT,
          seed: int = 0, device: str | None = None,
          foreground: bool = True, foreground_threshold: float | None = None,
          foreground_method: str = "contrast",
          window_foreground: bool = False, window_foreground_threshold: float = 0.025,
          vlad_intra_norm: bool = False, vlad_pooling: str = "sum",
          gmp_gamma: float = 1000.0, invert: bool | None = None,
          codebook_from: str | Path | None = None, whiten_dim: int | None = None,
          whiten_from: str | Path | None = None, scale_normalize: bool | None = None,
          target_module: float | None = None, scale_method: str | None = None):
    """Extract page embeddings for a folder of images.

    Grayscale inputs are replicated to 3 channels transparently. Output is a
    ``.npy``/parquet array plus a sidecar ``<output>.mapping.json`` recording
    image paths, embedding dim, and the producing model ID. For ``vlad`` the
    fitted codebook is saved next to the output.

    ``overrides`` accepts ``key=value`` strings for a small set of geometry knobs
    (``window_size``, ``overlap``, ``use_zones``, ``batch_size``). ``window_size``,
    ``use_zones`` and ``invert`` default from the checkpoint; ``overlap`` defaults
    to 0 (non-overlapping inference tiles) — use ``--set overlap=0.5`` to match a
    dense training grid.

    Script-scale normalization (:mod:`mole.prep.scale`) is applied when a target
    module is available — given as ``target_module``, or carried by the codebook's
    provenance — so the 224 px window spans the same amount of *script* on every
    page. Pages already normalized by ``mole prep`` are recognised and left
    untouched. ``scale_normalize=False`` disables it; ``True`` requires a target.
    """
    import torch

    pooling = Pooling(pooling)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device) if device else _pick_device()
    model, meta = load_backbone(checkpoint, map_location=str(dev))

    if foreground_threshold is None:   # method-appropriate default (needs patch_size)
        if foreground_method == "raven":
            # PAPER: t_fg = 10 foreground PIXELS per patch token (16x16 -> 10/256 = 3.9%).
            foreground_threshold = 10.0 / float(meta["patch_size"] ** 2)
        else:
            foreground_threshold = 0.05 if foreground_method == "contrast" else 0.02

    # Tier-1 head: project foreground patch tokens into the learned space before
    # pooling. pool_dim is the dimensionality everything downstream pools over.
    project_head, head_id = None, None
    pool_dim = meta["embed_dim"]
    if head is not None:
        if pooling is Pooling.CLS:
            raise ValueError("--head projects patch tokens; use mean/meanstd/cov/vlad "
                             "pooling, not cls")
        project_head, pool_dim, head_id = _load_head(head, meta["model_id"])

    settings = {"window_size": meta["window_size"], "overlap": _INFERENCE_OVERLAP,
                "use_zones": meta["use_zones"], "invert": meta.get("invert", False),
                "batch_size": batch_size}
    if invert is not None:  # explicit --invert/--no-invert wins over the checkpoint's value
        settings["invert"] = invert
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"--set expects key=value, got {ov!r}")
        key, raw = ov.split("=", 1)
        key = key.strip().removeprefix("data.")
        if key not in _OVERRIDABLE:
            raise KeyError(f"embed override {key!r} not in {sorted(_OVERRIDABLE)}")
        settings[key] = _OVERRIDABLE[key](raw)

    if vlad_pooling not in _vlad.VLAD_POOLINGS:
        raise ValueError(f"vlad_pooling must be one of {_vlad.VLAD_POOLINGS}, got {vlad_pooling!r}")
    _warn_on_version_mismatch(output.parent, meta["model_id"], pooling=pooling,
                              vlad_intra_norm=vlad_intra_norm, vlad_pooling=vlad_pooling)

    pages = _page_index(Path(input_dir), settings["window_size"], settings["overlap"],
                        settings["use_zones"])
    scaler, module_target = _resolve_scaler(
        [Path(input_dir)], codebook_from=codebook_from, scale_normalize=scale_normalize,
        target_module=target_module, scale_method=scale_method)
    transform = _build_transform(meta["model_size"])
    nct = meta["num_class_tokens"]

    if foreground and pooling is Pooling.CLS:
        # The class token is not a patch token, so per-patch foreground selection
        # cannot apply to it (mean/meanstd/vlad/patches all honour it).
        print("[mole] note: --foreground selects patch tokens; the CLS token isn't "
              "one, so it's ignored for cls pooling")

    fg_note = (f" foreground[{foreground_method}>{foreground_threshold:g}]" if foreground else "")
    wfg_note = (f" window-fg[>{window_foreground_threshold:g}]" if window_foreground else "")
    inv_note = " inverted" if settings["invert"] else ""
    scale_note = f" scale[{module_target:g}px]" if scaler is not None else ""
    print(f"[mole] embed model={meta['model_id']} dim={meta['embed_dim']} "
          f"pooling={pooling.value}{fg_note}{wfg_note}{inv_note}{scale_note} device={dev} "
          f"| {len(pages)} pages")
    n_win_total = n_win_kept = 0             # window pre-filter accounting

    rows: list[dict] = []
    vectors: list[np.ndarray] = []           # fixed-vector poolings (mean/cls)
    page_descriptors: list[np.ndarray] = []  # patch descriptors per page (patches/vlad)
    desc_images: list[str] = []              # image aligned with page_descriptors

    meta["invert"] = bool(settings["invert"])  # record the value actually applied

    # VLAD with an EXTERNAL codebook can encode each page on the fly and discard its
    # raw descriptors — otherwise every page's foreground tokens pile up in RAM and a
    # large test set (3600 HWI pages) OOM-kills the process. Transductive VLAD (fits a
    # codebook across all descriptors) and patches pooling still need them retained.
    stream_codebook = None
    if pooling is Pooling.VLAD and codebook_from is not None:
        stream_codebook = np.load(codebook_from).astype(np.float32)
        if stream_codebook.ndim != 2 or stream_codebook.shape[1] != pool_dim:
            raise ValueError(
                f"codebook {codebook_from} has shape {stream_codebook.shape}; expected "
                f"(K, {pool_dim}) to match the {pool_dim}-dim "
                f"{'head-projected ' if project_head else ''}descriptors")
        print(f"[mole] VLAD: streaming with external {stream_codebook.shape[0]}-cluster "
              f"codebook from {codebook_from} (per-page, low memory)", flush=True)
    vlad_vecs: list[np.ndarray] = []

    for entry in track(pages, "Embedding pages", unit="page"):
        img, wins = entry.path, entry.windows
        page = load_rgb(img, invert=settings["invert"])
        if scaler is not None:
            page, wins = _rescale_page(scaler, page, entry, settings)
        crops = [transform(page.crop((w.x, w.y, w.x + w.size, w.y + w.size))) for w in wins]
        n_win_total += len(crops)
        if window_foreground and crops:      # Raven's pre-ViT window filter (saves compute)
            keep_win = _window_foreground_mask(crops, window_foreground_threshold,
                                               method=foreground_method)
            crops = [c for c, k in zip(crops, keep_win.tolist()) if k]
        n_win_kept += len(crops)
        if not crops:                        # every window was blank -> no descriptors
            if pooling in (Pooling.MEAN, Pooling.MEANSTD, Pooling.COV, Pooling.CLS):
                vectors.append(np.zeros(_fixed_vector_dim(pooling, pool_dim, nct),
                                        dtype=np.float32))
                rows.append({"row": len(rows), "image": str(img), "n_windows": 0})
            elif stream_codebook is not None:
                vlad_vecs.append(np.zeros(stream_codebook.shape[0] * pool_dim, np.float32))
                desc_images.append(str(img))
            else:
                page_descriptors.append(np.zeros((0, pool_dim), np.float32))
                desc_images.append(str(img))
            continue
        tokens = _page_tokens(model, crops, dev, settings["batch_size"])

        if pooling is Pooling.CLS:            # class token — foreground N/A
            vec = pool_window(tokens, nct, Pooling.CLS).mean(dim=0)  # avg over windows
            vec = torch.nn.functional.normalize(vec, dim=0).numpy().astype(np.float32)
            vectors.append(vec)
            rows.append({"row": len(rows), "image": str(img), "n_windows": len(crops)})
        else:  # mean / meanstd / patches / vlad all aggregate foreground patch descriptors
            patches = patch_descriptors(tokens, nct)             # [W, num_patches, dim]
            if foreground:
                keep = _foreground_mask(crops, meta["patch_size"], foreground_threshold,
                                        method=foreground_method)
                if keep.shape[1] != patches.shape[1]:
                    raise ValueError(
                        f"foreground mask has {keep.shape[1]} patches but the model "
                        f"produced {patches.shape[1]} patch tokens per window "
                        f"(check patch_size={meta['patch_size']} / model_size={meta['model_size']})")
                desc = patches[keep].reshape(-1, meta["embed_dim"]).numpy().astype(np.float32)
            else:
                desc = patches.reshape(-1, meta["embed_dim"]).numpy().astype(np.float32)

            if project_head is not None:      # Tier-1 head: project patch tokens (linear commutes with the mean)
                desc = project_head(desc)

            if pooling in (Pooling.MEAN, Pooling.MEANSTD, Pooling.COV):  # codebook-free page vector
                if pooling is Pooling.COV:
                    vectors.append(_cov_pool(desc, pool_dim))
                else:
                    vectors.append(_mean_pool(desc, pooling is Pooling.MEANSTD, pool_dim))
                rows.append({"row": len(rows), "image": str(img), "n_windows": len(crops)})
            elif stream_codebook is not None:    # VLAD, external codebook: encode + discard
                vlad_vecs.append(_vlad.vlad_encode(desc, stream_codebook, intra_norm=vlad_intra_norm,
                                                   pooling=vlad_pooling, gmp_gamma=gmp_gamma))
                desc_images.append(str(img))
            else:                                # VLAD (transductive) / patches: retain
                page_descriptors.append(desc)
                desc_images.append(str(img))
                if pooling is Pooling.PATCHES:
                    start = len(rows)
                    rows.extend({"row": start + j, "image": str(img)} for j in range(len(desc)))

    if window_foreground and n_win_total:
        dropped = n_win_total - n_win_kept
        print(f"[mole] window-fg: kept {n_win_kept:,}/{n_win_total:,} windows "
              f"({dropped / n_win_total:.1%} skipped before the ViT)", flush=True)

    if stream_codebook is not None:
        matrix = (np.vstack(vlad_vecs) if vlad_vecs
                  else np.zeros((0, stream_codebook.shape[0] * meta["embed_dim"]), np.float32))
        codebook = stream_codebook
        rows.extend({"row": i, "image": img} for i, img in enumerate(desc_images))
    else:
        matrix, codebook = _assemble(pooling, vectors, page_descriptors, desc_images, rows,
                                     vlad_clusters, seed, intra_norm=vlad_intra_norm,
                                     vlad_pooling=vlad_pooling, gmp_gamma=gmp_gamma,
                                     codebook_from=codebook_from,
                                     max_descriptors=vlad_max_descriptors,
                                     kmeans_batch_size=kmeans_batch_size,
                                     kmeans_n_init=kmeans_n_init)

    whiten_transform = None
    did_whiten = (whiten or whiten_dim or whiten_from) and pooling is not Pooling.PATCHES
    if did_whiten:
        if whiten_from is not None:              # apply a transform fit on another split
            wt = np.load(whiten_from)
            whiten_apply = {"mean": wt["mean"], "proj": wt["proj"]}
            matrix = _apply_pca_whiten(matrix, whiten_apply)
            print(f"[mole] whiten: applied {whiten_apply['proj'].shape[1]}-dim transform "
                  f"from {whiten_from}", flush=True)
            meta["whiten_source"] = str(whiten_from)
        else:                                    # fit transductively (and save for reuse)
            matrix, whiten_transform = _fit_pca_whiten(matrix, dim=whiten_dim)
            meta["whiten_source"] = "fitted"
        meta["whitened"] = True
        meta["whiten_dim"] = int(matrix.shape[1])

    if pooling is Pooling.VLAD and codebook_from is None:   # codebook fitted here
        meta["vlad_kmeans_batch_size"] = int(kmeans_batch_size)
        meta["vlad_kmeans_n_init"] = int(kmeans_n_init)

    if scaler is not None:
        print(f"[mole] {scaler.note()}", flush=True)
        meta["scale_normalized"] = True
        meta["scale"] = scaler.summary()
    if window_foreground:
        meta["window_foreground"] = True
        meta["window_foreground_threshold"] = float(window_foreground_threshold)
        meta["window_kept_fraction"] = (n_win_kept / n_win_total) if n_win_total else 0.0
    # record the geometry ACTUALLY used (after --set / --invert), not the checkpoint's
    meta["checkpoint_geometry"] = {k: meta[k] for k in ("window_size", "overlap", "use_zones", "invert")
                                   if k in meta}
    for k in ("window_size", "overlap", "use_zones", "invert"):
        meta[k] = settings[k]
    meta["stride"] = max(1, round(settings["window_size"] * (1.0 - settings["overlap"])))
    if project_head is not None:                 # Tier-1 head-projected space (versioned artifact)
        meta["head"] = str(head)
        meta["head_id"] = head_id
        meta["head_out_dim"] = int(pool_dim)
    _write_output(output, matrix, rows, meta, pooling, bool(did_whiten), codebook,
                  vlad_clusters, seed, foreground=foreground,
                  foreground_threshold=foreground_threshold, foreground_method=foreground_method,
                  vlad_intra_norm=vlad_intra_norm, vlad_pooling=vlad_pooling,
                  gmp_gamma=gmp_gamma,
                  codebook_source=str(codebook_from) if codebook_from else "fitted",
                  whiten_transform=whiten_transform)
    return output


def _assemble(pooling, vectors, page_descriptors, desc_images, rows, vlad_clusters, seed,
              *, intra_norm: bool = True, vlad_pooling: str = "sum",
              gmp_gamma: float = 1000.0, codebook_from: str | Path | None = None,
              max_descriptors: int = 0,
              kmeans_batch_size: int = _vlad.KMEANS_BATCH_SIZE_DEFAULT,
              kmeans_n_init: int = _vlad.KMEANS_N_INIT_DEFAULT):
    """Turn per-page results into the final matrix (+ codebook for vlad).

    ``rows`` is already filled for mean/cls/patches; for vlad it is empty and
    gets one row per page here (rows and the matrix stay aligned).

    VLAD fits one codebook across the embedded set's descriptors, unless
    ``codebook_from`` points at a saved ``.codebook.npy`` (e.g. one fitted on a
    training split), which is then loaded and applied — the Raven-style
    fit-on-train / apply-on-test protocol.
    """
    if pooling in (Pooling.MEAN, Pooling.MEANSTD, Pooling.COV, Pooling.CLS):
        return np.vstack(vectors), None
    if pooling is Pooling.PATCHES:
        return np.vstack(page_descriptors), None
    # VLAD: obtain a codebook (fit here, or load an external one), then encode.
    import time

    dim = page_descriptors[0].shape[1]
    if codebook_from is not None:
        codebook = np.load(codebook_from).astype(np.float32)
        if codebook.ndim != 2 or codebook.shape[1] != dim:
            raise ValueError(
                f"codebook {codebook_from} has shape {codebook.shape}; expected "
                f"(K, {dim}) to match the {dim}-dim descriptors of this model")
        print(f"[mole] VLAD: using external {codebook.shape[0]}-cluster codebook "
              f"from {codebook_from}", flush=True)
    else:
        n_desc = sum(len(d) for d in page_descriptors)
        # The per-page arrays are needed again for encoding, so the fit pool is a
        # SECOND copy of the descriptors. Build it as small as the cap allows — a
        # subsample gathered page by page, never the full stack — and free it before
        # encoding: on HWI (3.5M x 384) the stack alone is 5.3 GB, and with a 1M
        # k-means batch on top the 24 GB box OOM-killed the run.
        if max_descriptors and n_desc > max_descriptors:
            pool = _gather_descriptor_sample(page_descriptors, max_descriptors, seed)
        else:
            pool = np.vstack(page_descriptors)
        print(f"[mole] VLAD: fitting {vlad_clusters}-cluster codebook on {len(pool):,} of "
              f"{n_desc:,} patch descriptors (seed {seed}, k-means batch "
              f"{kmeans_batch_size:,}, n_init {kmeans_n_init})…", flush=True)
        t0 = time.perf_counter()
        codebook = _vlad.fit_codebook(pool, n_clusters=vlad_clusters, seed=seed,
                                      batch_size=kmeans_batch_size, n_init=kmeans_n_init)
        del pool
        print(f"[mole] VLAD: codebook ready in {time.perf_counter() - t0:.1f}s", flush=True)
    mat = np.vstack([_vlad.vlad_encode(d, codebook, intra_norm=intra_norm,
                                       pooling=vlad_pooling, gmp_gamma=gmp_gamma)
                     for d in track(page_descriptors, "VLAD encoding", unit="page")])
    rows.extend({"row": i, "image": img} for i, img in enumerate(desc_images))
    return mat, codebook


def _gather_descriptor_sample(page_descriptors, n: int, seed: int) -> np.ndarray:
    """``n`` descriptors drawn uniformly (without replacement) across all pages.

    Equivalent to ``vstack(pages)[rng.choice(total, n)]`` but never materialises the
    stack: the chosen global indices are mapped back to (page, row) through the
    page offsets, so the peak extra memory is the sample itself.
    """
    counts = np.array([len(d) for d in page_descriptors])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    total = int(offsets[-1])
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(total, size=min(n, total), replace=False))
    out = np.empty((len(chosen), page_descriptors[0].shape[1]), dtype=np.float32)
    page = np.searchsorted(offsets, chosen, side="right") - 1
    for p in np.unique(page):
        sel = chosen[page == p] - offsets[p]
        out[page == p] = page_descriptors[p][sel]
    return out


def _pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _fit_pca_whiten(mat: np.ndarray, dim: int | None = None, eps: float = 1e-6):
    """Fit PCA-whitening on ``mat``; return ``(whitened_rows, transform)``.

    ``transform`` is ``{"mean": [D], "proj": [D, k]}`` — reusable on another matrix
    via :func:`_apply_pca_whiten` (Raven's fit-on-train / apply-on-test protocol).
    ``dim`` keeps only the top-``dim`` principal components (VLAD 38400 -> 384). The
    whitened rows are byte-for-byte what the old transductive code produced.
    """
    n = len(mat)
    mu = mat.mean(0, keepdims=True)
    x = mat - mu
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > eps * s.max() if s.size else np.array([], dtype=bool)
    if dim is not None and keep.size:
        top = np.zeros_like(keep)
        top[:dim] = True                      # SVD returns singular values descending
        keep = keep & top
    proj = (vt[keep].T / s[keep]) * np.sqrt(max(n - 1, 1))   # [D, k]; white = x @ proj
    transform = {"mean": mu.astype(np.float32), "proj": proj.astype(np.float32)}
    return _l2(x @ proj), transform


def _apply_pca_whiten(mat: np.ndarray, transform: dict) -> np.ndarray:
    """Apply a saved PCA-whitening ``transform`` (fit elsewhere) to ``mat``, re-L2'd."""
    proj = transform["proj"]
    if proj.shape[0] != mat.shape[1]:
        raise ValueError(
            f"whiten transform expects {proj.shape[0]}-dim input but the embeddings are "
            f"{mat.shape[1]}-dim — the codebook/pooling must match the one it was fit on")
    return _l2((mat - transform["mean"]) @ proj)


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


# ----------------------------------------------------------------------- output
def _warn_on_version_mismatch(out_dir: Path, model_id: str, pooling: "Pooling | None" = None,
                              vlad_intra_norm: bool | None = None,
                              vlad_pooling: str | None = None) -> None:
    """Warn if the output dir already holds INCOMPARABLE embeddings.

    Retrieval only makes sense within one embedding space, so an index must not mix
    embeddings that differ in anything that moves that space. The model version is the
    obvious axis; the VLAD normalisation is a subtler one — plain and intra-normalised
    VLAD are different spaces, so opting into ``--vlad-intra-norm`` for some archives
    of an index but not others silently breaks it. (Intra-norm helps skewed
    collections — see VLAD_ADAPTATION_RESULTS.md — but the *whole* index must agree.)
    The residual pooling (sum vs GMP) is the same kind of axis.
    """
    for sidecar in sorted(out_dir.glob("*.mapping.json")):
        try:
            meta = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        other = meta.get("model_id")
        if other is not None and other != model_id:
            print(f"[mole] WARNING: {sidecar.name} was produced by a DIFFERENT model "
                  f"({other} != {model_id}); mixing model versions in one index breaks "
                  f"retrieval. Use a separate output directory.")
        # VLAD normalisation only matters when both sides are VLAD.
        if (pooling is Pooling.VLAD and meta.get("pooling") == "vlad"
                and vlad_intra_norm is not None and "vlad_intra_norm" in meta
                and bool(meta["vlad_intra_norm"]) != bool(vlad_intra_norm)):
            print(f"[mole] WARNING: {sidecar.name} used vlad_intra_norm="
                  f"{bool(meta['vlad_intra_norm'])} but this run uses {bool(vlad_intra_norm)}; "
                  f"plain and intra-normalised VLAD are different spaces — mixing them in one "
                  f"index breaks retrieval. Use a separate output directory or re-embed both "
                  f"the same way.")
        if (pooling is Pooling.VLAD and meta.get("pooling") == "vlad"
                and vlad_pooling is not None
                and meta.get("vlad_pooling", "sum") != vlad_pooling):
            print(f"[mole] WARNING: {sidecar.name} used vlad_pooling="
                  f"{meta.get('vlad_pooling', 'sum')} but this run uses {vlad_pooling}; "
                  f"sum- and GMP-pooled VLAD are different spaces — mixing them in one "
                  f"index breaks retrieval. Use a separate output directory or re-embed both "
                  f"the same way.")


def _write_output(output: Path, matrix, rows, meta, pooling, whiten, codebook,
                  vlad_clusters, seed, *, foreground: bool = False,
                  foreground_threshold: float = 0.02, foreground_method: str = "intensity",
                  vlad_intra_norm: bool = True, vlad_pooling: str = "sum",
                  gmp_gamma: float = 1000.0, codebook_source: str = "fitted",
                  whiten_transform: dict | None = None) -> None:
    if output.suffix == ".parquet":
        _write_parquet(output, matrix, rows)
    else:
        np.save(output if output.suffix == ".npy" else output.with_suffix(".npy"), matrix)

    sidecar = {
        **meta,
        "pooling": pooling.value,
        "whiten": bool(whiten),
        "embed_matrix_shape": list(matrix.shape),
        "n_rows": len(rows),
        "foreground_filter": bool(foreground),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "rows": rows,
    }
    if foreground:
        sidecar["foreground_threshold"] = float(foreground_threshold)
        sidecar["foreground_method"] = foreground_method
    if pooling is Pooling.VLAD:
        cb_path = output.with_suffix(".codebook.npy")
        np.save(cb_path, codebook)
        sidecar["vlad_clusters"] = int(codebook.shape[0])
        sidecar["vlad_seed"] = int(seed)
        sidecar["vlad_intra_norm"] = bool(vlad_intra_norm)
        sidecar["vlad_pooling"] = vlad_pooling
        if vlad_pooling == "gmp":
            sidecar["vlad_gmp_gamma"] = float(gmp_gamma)
        sidecar["vlad_codebook_source"] = codebook_source
        sidecar["codebook"] = str(cb_path.name)
    if whiten_transform is not None:             # save so a test split can --whiten-from it
        w_path = output.with_suffix(".whiten.npz")
        np.savez(w_path, mean=whiten_transform["mean"], proj=whiten_transform["proj"])
        sidecar["whiten_transform"] = str(w_path.name)
    output.with_suffix(".mapping.json").write_text(json.dumps(sidecar, indent=2))
    print(f"[mole] ✓ wrote {tuple(matrix.shape)} embeddings → {output}")
    print(f"[mole] ✓ sidecar → {output.with_suffix('.mapping.json')}")


def _write_parquet(output: Path, matrix, rows) -> None:
    try:
        import pandas as pd
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "parquet output needs pandas/pyarrow: pip install 'mole[parquet]'") from e

    df = pd.DataFrame(matrix, columns=[f"d{i}" for i in range(matrix.shape[1])])
    df.insert(0, "image", [r["image"] for r in rows])
    df.to_parquet(output)
