"""Flatten a page along its text lines, so that the writing runs level.

Folded or obliquely photographed parchment makes lines sag, climb and ripple. The
text lines found by Manicule (:mod:`mole.prep.lines`) say how the writing slopes where
it runs; a smooth slope field over the whole page fills in the rest. Following that
field from the middle column outwards turns every output row into one "line of
writing". Columns of pixels therefore only move **up or down**: rows cannot cross, no
text is repeated, and letters are neither rotated nor moved sideways (on a steep line
they come out slightly sheared). Letters squashed in a crease stay squashed.

The page grows by the wedges the shift leaves at the top and bottom. Those are filled
with the page's median tone and reported in :attr:`Flattened.valid`, so that nothing
in them is ever taken for ink.

Writer retrieval, mAP on curved and on flattened pages at the same script size
(Sauvola, VLAD-100, December 2026; * = beyond chance, bootstrap over the hands):

    collection   Raven's encoder    a second encoder, not trained on these pages
    antwerp      0.780  0.786       0.852  0.848
    comital      0.668  0.679 *     0.776  0.774
    utrecht      0.535  0.536       0.688  0.690
    gysseling    0.728  0.729       0.781  0.778

So: a small gain at best, and no loss beyond chance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from mole.prep.lines import LineTrace, fit_centre

MIN_LENGTH = 5.0            # lines shorter than this (in line heights) do not steer the page
STEP = 0.25                 # grid step of the slope field, in line heights
SLOPE_SMOOTH = 2.0          # smoothing of a line's own slope, in line heights
REACH = ((1, 1.0), (3, 1e-2), (9, 1e-4), (40, 1e-6))   # widening neighbourhoods and their weight
ROUNDS = 2                  # the second round removes what the first left
MARGIN = 0.25               # room above and below the page, as a share of its height
EDGE = 6                    # px along the filled wedges where thresholding is not trusted


@dataclass(frozen=True)
class Flattened:
    """A flattened page. ``valid`` is False on the filled wedges."""

    image: Any                          # PIL image
    valid: Any                          # (H, W) bool array
    lines: tuple[LineTrace, ...]        # the steering lines, on the flattened page
    bend_before: float                  # how far a typical line drifts, in line heights
    bend_after: float
    _rows: Any = None                   # source row of every output pixel

    def warp_mask(self, mask):
        """Carry a boolean mask of the original page (e.g. its text zone) along."""
        import numpy as np

        rows = np.round(self._rows).astype(int)
        inside = (rows >= 0) & (rows < mask.shape[0])
        cols = np.arange(mask.shape[1])[None]
        return mask[np.clip(rows, 0, mask.shape[0] - 1), cols] & inside


def _slope_field(traces, t: float, step: float, rows: int, cols: int, y0: float):
    """Slope of the writing on a grid: exact near the lines, ever smoother away from them."""
    import numpy as np
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    total, weight = np.zeros((rows, cols)), np.zeros((rows, cols))
    for x, y in traces:
        slope = np.gradient(gaussian_filter1d(y, SLOPE_SMOOTH * t, mode="nearest"))
        i = np.clip(np.round((y - y0) / step).astype(int), 0, rows - 1)
        j = np.clip((x / step).astype(int), 0, cols - 1)
        np.add.at(total, (i, j), slope)
        np.add.at(weight, (i, j), 1.0)
    num = den = 0.0
    for reach, share in REACH:
        sigma = (2.5 * reach * t / step, 3.0 * reach * t / step)
        num = num + share * gaussian_filter(total, sigma, mode="nearest")
        den = den + share * gaussian_filter(weight, sigma, mode="nearest")
    return num / np.maximum(den, 1e-30)


def _follow(slope, step: float, grid_y):
    """Rows that start level in the middle column and follow the slope both ways (midpoint rule)."""
    import numpy as np

    rows, cols = slope.shape
    out = np.zeros((rows, cols))
    mid = cols // 2
    out[:, mid] = grid_y
    for order, d in ((range(mid + 1, cols), 1), (range(mid - 1, -1, -1), -1)):
        for j in order:
            y = out[:, j - d]
            k = np.interp(y, grid_y, slope[:, j - d])
            k2 = np.interp(y + d * step * k, grid_y, slope[:, j])
            out[:, j] = y + d * step * 0.5 * (k + k2)
    return out


def _bend(traces, t: float) -> float:
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    return float(np.median([np.ptp(gaussian_filter1d(y, t, mode="nearest")) / t
                            for _, y in traces]))


def flatten_page(page, ink, lines: Sequence[LineTrace]) -> Flattened | None:
    """Flatten ``page`` along ``lines``; ``None`` if too few lines were found to steer by.

    ``ink`` is the page's boolean ink mask (same size), ``lines`` its traces in page pixels.
    """
    import cv2
    import numpy as np
    from PIL import Image

    h, w = ink.shape
    lines = [ln for ln in lines if len(ln.x) and ln.x[-1] < w]
    if not lines:
        return None
    t = float(np.median([ln.height for ln in lines]))
    lines = [ln for ln in lines if len(ln.x) >= max(4, MIN_LENGTH * t)]
    if not lines:
        return None
    traces = [(ln.x.astype(float), fit_centre(ink, ln)) for ln in lines]

    step = max(2.0, STEP * t)
    y0 = -(MARGIN * h + 4 * t)
    rows, cols = int((h - 2 * y0) / step) + 2, int(w / step) + 2
    grid_y = y0 + step * np.arange(rows)
    source, flat = None, traces                     # source[i, j] = page row shown at grid (i, j)
    for _ in range(ROUNDS):
        moved = _follow(_slope_field(flat, t, step, rows, cols, y0), step, grid_y)
        source = moved if source is None else np.stack(
            [np.interp(moved[:, j], grid_y, source[:, j]) for j in range(cols)], axis=1)
        flat = []
        for x, y in traces:
            at = np.clip(x / step, 0, cols - 1.001).astype(int)
            level = np.empty(len(x))
            for j in np.unique(at):
                here = at == j
                level[here] = np.interp(y[here], source[:, j], grid_y)
            flat.append((x, level))

    shown = np.flatnonzero(((source >= 0) & (source <= h - 1)).mean(axis=1) > 0.02)
    first, height = shown[0], int((shown[-1] - shown[0]) * step)
    if height < 1:
        return None
    # float32 throughout: OpenCV misreads float64 maps
    map_x = np.tile(np.arange(w, dtype=np.float32), (height, 1))
    grid_i = (first + np.arange(height) / step).astype(np.float32)
    map_y = cv2.remap(source.astype(np.float32), map_x / np.float32(step),
                      np.repeat(grid_i[:, None], w, axis=1), cv2.INTER_LINEAR)
    a = np.asarray(page)
    fill = np.median(a.reshape(h * w, -1)[::97], axis=0)
    out = cv2.remap(a, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=tuple(int(v) for v in fill))
    top = y0 + first * step
    return Flattened(
        image=Image.fromarray(out), valid=(map_y >= 0) & (map_y <= h - 1),
        lines=tuple(LineTrace(ln.x, y - top, ln.height) for ln, (_, y) in zip(lines, flat)),
        bend_before=_bend(traces, t), bend_after=_bend(flat, t), _rows=map_y)


def trusted(valid, size: tuple[int, int] | None = None):
    """``valid`` resized to ``size`` (w, h), less a thin edge along the filled wedges."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation

    if size is not None and size != valid.shape[::-1]:
        valid = np.asarray(Image.fromarray(valid.astype(np.uint8)).resize(size, Image.NEAREST)) > 0
    if valid.all():
        return valid
    return ~binary_dilation(~valid, np.ones((3, 3), bool), iterations=EDGE)
