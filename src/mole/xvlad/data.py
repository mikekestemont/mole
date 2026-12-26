"""Inputs for X-VLAD: labelled pages, ink-centred patches, or ViT patch tokens.

A *pool* holds, per page, a fixed sample of local inputs (32 px grey patches, or
ViT tokens). Training draws random subsets from it; no image is decoded twice.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mole.data.datasets import IMAGE_EXTENSIONS
from mole.data.patches import load_rgb
from mole.progress import track

PATCH = 32
DEFAULT_MODULE = 20.0          # line-body height (px) pages are resampled to
SCALE_CLAMP = (0.2, 2.0)


@dataclass(frozen=True)
class Page:
    path: Path
    writer: str                # "<dataset>/<hand_id>"


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir()
                  if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."))


def labelled_pages(folder: str | Path, labels: str | Path | None = None, *,
                   name: str | None = None) -> list[Page]:
    """Pages of ``folder`` that have a ``hand_id`` in ``labels`` (default ``labels.csv``).

    Rows are matched on the file STEM, so a label file naming ``x.JPG`` also
    labels the binarised ``x.png``.
    """
    folder = Path(folder)
    labels = Path(labels) if labels else folder / "labels.csv"
    name = name or folder.name
    with labels.open(newline="", encoding="utf-8-sig") as fh:
        hands = {Path(r["filename"]).stem: r["hand_id"].strip()
                 for r in csv.DictReader(fh) if (r.get("hand_id") or "").strip()}
    return [Page(p, f"{name}/{hands[p.stem]}") for p in list_images(folder) if p.stem in hands]


def ink_page(path: str | Path, module: float | None = DEFAULT_MODULE) -> np.ndarray:
    """A page as grey uint8, dark ink on light ground, resampled to ``module``.

    Meant for binarised pages (either polarity). ``module=None`` keeps the
    native resolution.
    """
    from PIL import Image

    from mole.prep.scale import estimate_module, resample

    img = load_rgb(path).convert("L")
    a = np.asarray(img)
    if a.mean() < 128:                                   # ink is the minority tone
        img = Image.fromarray(255 - a)
    if module:
        found = estimate_module(img, method="profile").module
        if found:
            factor = float(np.clip(module / found, *SCALE_CLAMP))
            img = resample(img, factor)
    return np.asarray(img, dtype=np.uint8)


def ink_patches(page: np.ndarray, n: int, rng: np.random.Generator,
                size: int = PATCH) -> np.ndarray:
    """``n`` patches ``[n, size, size]`` centred on random ink pixels."""
    ys, xs = np.nonzero(page < 128)
    if len(ys) == 0:
        return np.full((n, size, size), 255, np.uint8)
    pick = rng.choice(len(ys), size=n, replace=len(ys) < n)
    half = size // 2
    padded = np.pad(page, half, constant_values=255)
    # +half for the padding, -half for the patch's top-left corner
    rows = ys[pick, None] + np.arange(size)
    cols = xs[pick, None] + np.arange(size)
    return padded[rows[:, :, None], cols[:, None, :]]


def seed_for(name: str, seed: int = 0) -> np.random.Generator:
    """A per-page generator that does not depend on the order pages are read in."""
    digest = hashlib.sha256(f"{seed}/{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class _PatchJob:
    """Picklable worker: one page -> its patch pool."""

    def __init__(self, per_page: int, module: float | None, seed: int):
        self.per_page, self.module, self.seed = per_page, module, seed

    def __call__(self, path: Path) -> np.ndarray:
        return ink_patches(ink_page(path, self.module), self.per_page,
                           seed_for(path.name, self.seed))


def patch_pool(pages: list[Page], *, per_page: int = 512,
               module: float | None = DEFAULT_MODULE, seed: int = 0,
               workers: int = 4) -> list[np.ndarray]:
    """One ``[per_page, 32, 32]`` uint8 array per page."""
    from multiprocessing import get_context

    job = _PatchJob(per_page, module, seed)
    paths = [p.path for p in pages]
    if workers <= 1:
        return [job(p) for p in track(paths, description="patches")]
    with get_context("spawn").Pool(workers) as pool:
        return list(track(pool.imap(job, paths), total=len(paths), description="patches"))


class TokenSource:
    """Foreground ViT patch tokens of a page, under mole's HWI reproduction rules.

    224 px non-overlapping windows, windows with <=2.5% ink skipped, patch tokens
    with >=10 ink pixels kept. The page is presented white-on-black, the polarity
    the published Historical-WI checkpoint was trained on. ``module`` resamples
    each page to that line-body height first (``None``: native resolution).
    """

    def __init__(self, checkpoint: str | Path, device, batch_size: int = 64,
                 module: float | None = None):
        self.module = module
        from mole.embed.extract import _build_transform, load_backbone

        model, meta = load_backbone(checkpoint, map_location="cpu")
        self.model = model.to(device)
        self.meta, self.device, self.batch_size = meta, device, batch_size
        self.transform = _build_transform(meta["model_size"])

    def __call__(self, path: str | Path, max_tokens: int = 0,
                 rng: np.random.Generator | None = None) -> np.ndarray:
        from PIL import Image

        from mole.data.patches import window_coords
        from mole.embed.extract import (_foreground_mask, _page_tokens,
                                        _window_foreground_mask)
        from mole.embed.pooling import patch_descriptors

        img = Image.fromarray(255 - ink_page(path, self.module)).convert("RGB")
        wins = window_coords(img.width, img.height, 224, 0.0, None)
        crops = [self.transform(img.crop((w.x, w.y, w.x + w.size, w.y + w.size))) for w in wins]
        keep = _window_foreground_mask(crops, 0.025, "raven")
        crops = [c for c, k in zip(crops, keep.tolist()) if k] or crops
        tokens = _page_tokens(self.model, crops, self.device, self.batch_size)
        desc = patch_descriptors(tokens, self.meta["num_class_tokens"])
        desc = desc.reshape(-1, desc.shape[-1])
        mask = _foreground_mask(crops, self.meta["patch_size"], 10 / 256, "raven").reshape(-1)
        out = desc[mask].numpy().astype(np.float32)
        if len(out) == 0:
            out = desc.numpy().astype(np.float32)
        if max_tokens and len(out) > max_tokens:
            rng = rng or seed_for(Path(path).name)
            out = out[rng.choice(len(out), max_tokens, replace=False)]
        return out


def token_pool(source: TokenSource, pages: list[Page], *, per_page: int = 1024,
               seed: int = 0) -> list[np.ndarray]:
    """One ``[<=per_page, dim]`` float16 array per page."""
    return [source(p.path, per_page, seed_for(p.path.name, seed)).astype(np.float16)
            for p in track(pages, description="tokens")]
