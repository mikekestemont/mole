"""Keep only the writing that stands on parchment: mounts, torn edges, holes and gutters go.

A fragment photographed on a mount leaves a thick black contour after thresholding, and a
dark mount leaves a cloud of dots. Wiping whatever lies outside the text outline is not
enough, because the edge often runs right along the letters. So the page is cleaned
*before* it is thresholded:

1. Manicule outlines the text blocks (``zones.json``, or detected on the spot).
2. SAM 2.1 (Meta, Apache-2.0) is pointed at blank spots inside each block and returns the
   sheet they lie on. Nothing is assumed about the colour of the mount.
3. Holes are spots inside the sheet with the colour the mount has *in the same photo*, as
   long as they are thicker than any pen stroke.
4. Everything that is not parchment is painted in the tone of the parchment next to it, so
   that no edge is left to turn into ink.

After thresholding, everything outside the text blocks (grown by a small margin) is turned
white, which also clears the space between columns. Known limits: pages where no text is
found stay as they are; sewing threads, narrow slits and wormholes still count as ink, as
does decoration inside a text block.

Off by default, because it does not always pay. Writer retrieval, mAP on artificial
fragments: torn pieces of charters on black, grey and light mounts, already cropped to
their text (VLAD-100, December 2026; * = beyond chance, bootstrap over the hands):

    collection   pages, encoder         as is   masked   true edge known
    antwerp      Sauvola, Raven's       0.733   0.763 *  0.758
                 DocRes, Raven's        0.809   0.821 *  0.817
                 DocRes, fine-tuned     0.833   0.830    0.836
    comital      Sauvola, Raven's       0.637   0.641    0.641
                 DocRes, Raven's        0.736   0.723 *  0.722
                 DocRes, fine-tuned     0.758   0.744 *  0.744

So: worth trying with Sauvola, above all on dark mounts; DocRes with a fine-tuned encoder
is better anyway and gains nothing from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SAM_ENV = "MOLE_SAM_WEIGHTS"
SAM_FILE = "sam2.1_l.pt"
SAM_URL = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{SAM_FILE}"
SAM_SHA256 = "ab7e1ac9cb9f6eb3bcf197ece044f06a707ec49129361a2b47e93e1db6989efd"

WORK_SIDE = 1600        # px, longest side at which parchment is looked for
SPOTS = 6               # blank spots per text block shown to SAM
MIN_KEPT = 0.5          # SAM went wrong if less than this share of the text area is parchment
MIN_HOLE = 0.22         # inner radius of the smallest hole, in line heights (a pen stroke is thinner)
MIN_MOUNT = 0.005       # share of the photo the mount must fill before its colour is trusted
MARGIN = 0.4            # margin kept around a text block, in line heights
DEFAULT_LINE = 20.0     # line height at WORK_SIDE when no line is found

Outline = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class Cleaned:
    """A page whose mount is painted over. ``keep`` marks the text blocks and their margin."""

    image: Any              # PIL image, same size as the page
    keep: Any               # (H, W) bool
    parchment: Any          # (H, W) bool; None if SAM's answer was not usable
    kept: float             # share of the text area that is parchment


def sam_weights_path(weights: str | Path | None = None) -> Path:
    """Local path of the SAM 2.1 weights (449 MB), fetched on first use and checked."""
    import os
    import urllib.request

    from mole.prep.docres import _sha256

    given = weights or os.environ.get(SAM_ENV)
    if given:
        path = Path(given).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"SAM weights not found at {path}")
        return path
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = base / "mole" / "sam" / SAM_FILE
    if path.is_file():
        if _sha256(path) != SAM_SHA256:
            raise RuntimeError(f"SAM weights at {path} fail the SHA-256 check; delete the file "
                               "to refetch")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    print(f"[mole] sam: fetching weights (449 MB) from {SAM_URL}")
    urllib.request.urlretrieve(SAM_URL, part)  # noqa: S310 - fixed https URL
    if _sha256(part) != SAM_SHA256:
        part.unlink(missing_ok=True)
        raise RuntimeError("downloaded SAM weights fail the SHA-256 check; nothing kept")
    part.replace(path)
    return path


def outline_mask(outlines: Sequence[Outline], size: tuple[int, int], margin: float = 0.0):
    """Boolean page mask of the text blocks, each grown by ``margin`` px."""
    import cv2
    import numpy as np

    w, h = size
    mask = np.zeros((h, w), np.uint8)
    for o in outlines:
        if len(o) > 2:
            cv2.fillPoly(mask, [np.round(np.asarray(o)).astype(np.int32)], 1)
    if margin >= 1:
        far = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) if mask.any() else None
        return far <= margin if far is not None else mask > 0
    return mask > 0


def blank_spots(rgb, outline: Outline, n: int = SPOTS) -> list[list[int]]:
    """``n`` spots spread over a text block, each on bare parchment between the letters."""
    import cv2
    import numpy as np

    h, w = rgb.shape[:2]
    block = cv2.erode(outline_mask([outline], (w, h)).astype(np.uint8), np.ones((5, 5)))
    ys, xs = np.nonzero(block)
    if len(xs) < 20 * n:
        return []
    pts = np.float32(np.c_[xs, ys])
    pts = pts[np.random.default_rng(0).choice(len(pts), min(4000, len(pts)), replace=False)]
    cv2.setRNGSeed(0)
    _, _, centres = cv2.kmeans(pts, n, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.5).astype(float)
    r = max(6, int(0.03 * max(h, w)))
    spots = []
    for x, y in centres:
        x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
        near = block[y0:int(y) + r, x0:int(x) + r] > 0
        if not near.any():
            continue
        g = grey[y0:int(y) + r, x0:int(x) + r]
        # light, but not the lightest: that may be a repair or a reflection
        i, j = np.unravel_index(
            np.argmin(np.where(near, np.abs(g - np.percentile(g[near], 80)), np.inf)), g.shape)
        spots.append([int(x0 + j), int(y0 + i)])
    return spots


def _tidy(mask):
    """Smooth SAM's speckle and close pinpricks."""
    import cv2
    import numpy as np
    from scipy import ndimage as nd

    mask = cv2.medianBlur(mask.astype(np.uint8) * 255, 7) > 127
    gaps, n = nd.label(~mask)
    if n:
        small = np.bincount(gaps.ravel()) < 4e-4 * mask.size
        small[0] = False
        mask = mask | small[gaps]
    return mask


def _spread(values, centre):
    import numpy as np

    return np.median(np.abs(values - centre), axis=0) * 1.5 + 4


def find_holes(rgb, sheet, line: float):
    """Spots inside ``sheet`` that show the mount: same colour as outside, thicker than a stroke."""
    import cv2
    import numpy as np
    from scipy import ndimage as nd

    none = np.zeros_like(sheet)
    if not sheet.any():
        return none
    r = max(3, int(round(0.35 * line)) | 1)
    # closing removes the writing, so that what is still dark is no letter
    bare = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    lab = cv2.cvtColor(cv2.medianBlur(bare, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    base = np.median(lab[sheet], axis=0)
    spread = _spread(lab[sheet], base)
    outside = nd.binary_erosion(~sheet, iterations=max(3, r // 2), border_value=1)
    if outside.mean() < MIN_MOUNT:
        return none
    px = lab[outside]
    px = px[np.random.default_rng(0).choice(len(px), min(6000, len(px)), replace=False)]
    if len(px) < 4:
        return none
    cv2.setRNGSeed(0)
    _, member, tones = cv2.kmeans(px, 4, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    hole = none.copy()
    for i, tone in enumerate(tones):
        distinct = (np.abs(tone - base) / spread).max() > 6   # else it is parchment SAM left out
        if distinct and (member == i).mean() > 0.05:
            hole |= np.linalg.norm(lab - tone, axis=2) < 0.35 * np.linalg.norm(tone - base)
    hole &= sheet
    parts, n = nd.label(hole)
    if not n:
        return none
    depth = cv2.distanceTransform(np.pad(hole, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    thick = nd.maximum(depth, parts, np.arange(n + 1)) >= MIN_HOLE * line
    thick[0] = False
    return nd.binary_dilation(thick[parts], iterations=3) & sheet


def _wide_blur(a, sigma: float):
    """Gaussian blur; a wide one is done on a shrunken copy, where it costs next to nothing."""
    import cv2

    h, w = a.shape[:2]
    f = max(1.0, sigma / 6)
    if f > 1:
        a = cv2.resize(a, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
    out = cv2.GaussianBlur(a, (0, 0), sigma / f)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR) if f > 1 else out


def paint_mount(page, parchment, line: float, small: tuple[int, int]):
    """``page`` with everything outside ``parchment`` in the tone of the parchment nearby.

    The tones are worked out at the ``small`` size (w, h); ``line`` is in pixels of that size.
    """
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(page.convert("RGB"))
    core = cv2.erode(cv2.resize(parchment.astype(np.uint8), small, interpolation=cv2.INTER_AREA),
                     np.ones((3, 3), np.uint8), iterations=max(1, round(0.12 * line)),
                     borderValue=1).astype(np.float32)
    if core.sum() < 1:
        return page
    bare = cv2.resize(rgb, small, interpolation=cv2.INTER_AREA)
    k = max(3, int(0.8 * line))
    bare = cv2.morphologyEx(bare, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(np.float32)

    tone = np.broadcast_to(np.median(bare[core > 0], axis=0), bare.shape).astype(np.float32)
    for reach in (8.0, 1.2):                    # far first, then refined close to the edge
        sigma = reach * line
        weight = _wide_blur(core, sigma)[..., None]
        local = _wide_blur(bare * core[..., None], sigma) / np.maximum(weight, 1e-6)
        trust = np.clip(weight / 0.05, 0, 1)
        tone = trust * local + (1 - trust) * tone

    size = (rgb.shape[1], rgb.shape[0])
    fill = cv2.resize(tone, size, interpolation=cv2.INTER_LINEAR)
    stay = cv2.resize(core, size, interpolation=cv2.INTER_LINEAR)[..., None] > 0.5
    return Image.fromarray(np.where(stay, rgb, np.clip(fill, 0, 255)).astype(np.uint8))


class ParchmentFinder:
    """Finds the sheet that given text blocks are written on, with SAM 2.1."""

    def __init__(self, weights: str | Path | None = None, device: str | None = None):
        import torch

        try:
            from ultralytics import SAM
        except ImportError as e:
            raise ImportError("masking the background needs pip install 'mole[detect]'") from e
        self.model = SAM(str(sam_weights_path(weights)))
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")

    def _segment(self, rgb, spots):
        import numpy as np

        r = self.model(rgb[..., ::-1].copy(), points=[spots], labels=[[1] * len(spots)],
                       device=self.device, verbose=False)[0]
        if r.masks is None or not len(r.masks.data):
            return np.zeros(rgb.shape[:2], bool)
        return r.masks.data[0].cpu().numpy() > 0

    def __call__(self, rgb, outlines: Sequence[Outline], line: float):
        """Parchment mask of ``rgb`` (H, W, 3), or ``None`` without usable text blocks."""
        import cv2
        import numpy as np

        spots = [s for s in (blank_spots(rgb, o) for o in outlines) if s]
        if not spots:
            return None
        sheet = np.any([self._segment(rgb, s) for s in spots], axis=0)
        if len(spots) > 1 and sheet.any():
            # SAM may stop at the edge of a column; asked for all columns at once it takes the
            # sheet. What that adds must look like the parchment found so far.
            added = self._segment(rgb, [p for s in spots for p in s[::2]]) & ~sheet
            if added.any():
                lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                base = np.median(lab[sheet], axis=0)
                off = np.abs(np.median(lab[added], axis=0) - base) / _spread(lab[sheet], base)
                if off.max() < 4:
                    sheet = sheet | added
        sheet = _tidy(sheet)
        return sheet & ~find_holes(rgb, sheet, line)


def clean_page(page, outlines: Sequence[Outline], finder) -> Cleaned | None:
    """Paint over the mount of ``page``; ``None`` if there is no text block to go by.

    ``outlines`` are in page pixels; ``finder`` is a :class:`ParchmentFinder`.
    """
    import numpy as np
    from PIL import Image

    from mole.prep.lines import _release_cuda, find_lines

    outlines = [o for o in outlines if len(o) > 2]
    if not outlines:
        return None
    w, h = page.size
    s = min(1.0, WORK_SIDE / max(w, h))
    small = page.convert("RGB").resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    sx, sy = small.width / w, small.height / h
    scaled = [[(x * sx, y * sy) for x, y in o] for o in outlines]
    heights = [ln.height for ln in find_lines(small)]
    line = float(np.median(heights)) if heights else DEFAULT_LINE

    keep = outline_mask(outlines, (w, h), MARGIN * line / s)
    sheet = finder(np.asarray(small), scaled, line)
    _release_cuda()
    text = outline_mask(scaled, small.size)
    kept = float(sheet[text].mean()) if sheet is not None and text.any() else 0.0
    if kept < MIN_KEPT:
        return Cleaned(page, keep, None, kept)
    painted = paint_mount(page, sheet, line, small.size)
    full = np.asarray(Image.fromarray(sheet.astype(np.uint8)).resize((w, h), Image.NEAREST)) > 0
    return Cleaned(painted, keep, full, kept)
