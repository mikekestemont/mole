"""Text lines found by Manicule, straightened and measured: the ``straight`` script module.

The measure is Tim Raven's line body: the **length-weighted median full width at
half maximum of the ink of the detected text lines**. This module supplies the
three steps around that sentence:

1. **Find** the lines with the fine-tuned Manicule segmentation model
   (:class:`LineFinder`; same weights as the text-zone detector). Only the course
   of each line is taken from it, never its height.
2. **Straighten** each line (:func:`straighten`). Charter lines are long and rarely
   flat, and a curve left in smears the ink band: every column is shifted up or down
   by the smoothed centre of the line mask, and then once more by the offset at which
   its ink fits the mean profile of the line best. Letters are not sheared or rotated.
3. **Measure** the ink band at half its peak, in pieces a few line heights long, so
   that whatever curvature is left within a line does not widen the band.

Where Manicule runs from one line into the next, the trace makes a step no written
line makes; :func:`split_jumps` cuts the trace there.

The detector-free ``lines`` method reads about 8 % higher on the same pages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

MIN_MASK_WIDTH = 10         # mask px: shorter line masks are fragments
CENTRE_SMOOTH = 1.5         # smoothing of the traced centre, in line heights
STRIP_HALF = 1.8            # half height of the straightened strip, in line heights
FIT_SHIFT = 0.35            # largest extra shift from the ink fit, in line heights
FIT_WINDOW = 3.0            # columns pooled for that fit, in line heights
PIECE = 4.0                 # length of a measured piece, in line heights
PROFILE_SMOOTH = 0.04       # profile smoothing, as a fraction of the line height
PEAK_REACH = 0.6            # the band's peak lies this close to the centre (line heights)
MAX_HALF = 1.2              # a half-maximum crossing further out than this = merged lines
MIN_PIECES = 3              # fewer measured pieces than this = unmeasurable
JUMP_WINDOW = 2.0           # a jump is judged over this many line heights ...
JUMP_RISE = 0.6             # ... and is a rise this far (line heights) off the line's own slope
MIN_RUN = 3.0               # stretches shorter than this after a cut are dropped


@dataclass(frozen=True)
class LineTrace:
    """The course of one text line: centre row per column, and the line's height (px)."""

    x: object               # int array, consecutive columns
    y: object               # float array, centre row at each column
    height: float           # median thickness of the line mask; a yardstick, not the measure

    def scaled(self, factor: float) -> "LineTrace":
        """The same line on a page resampled by ``factor``."""
        import numpy as np

        x = np.arange(int(self.x[0] * factor), max(int(self.x[0] * factor) + 1,
                                                    int(self.x[-1] * factor) + 1))
        return LineTrace(x, np.interp(x, self.x * factor, self.y * factor),
                         self.height * factor)


def trace_mask(mask, gain: float, left: float, top: float, width: int) -> LineTrace | None:
    """Trace one line mask, mapped from letterboxed mask pixels to page pixels."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    thick = mask.sum(axis=0)
    cols = np.flatnonzero(thick)
    if len(cols) < MIN_MASK_WIDTH:
        return None
    rows = np.arange(mask.shape[0])
    px = (cols + 0.5 - left) / gain
    py = ((mask[:, cols] * rows[:, None]).sum(axis=0) / thick[cols] + 0.5 - top) / gain
    height = float(np.median(thick[cols])) / gain
    x = np.arange(max(0, int(px[0])), min(width, int(px[-1]) + 1))
    if not len(x):
        return None
    y = gaussian_filter1d(np.interp(x, px, py), CENTRE_SMOOTH * height, mode="nearest")
    return LineTrace(x, y, height)


def split_jumps(line: LineTrace) -> list[LineTrace]:
    """Cut a trace where it steps onto a neighbouring line; an ordinary line comes back whole."""
    import numpy as np

    reach = int(round(JUMP_WINDOW * line.height))
    if reach < 1 or len(line.x) <= 2 * reach:
        return [line]
    rise = line.y[reach:] - line.y[:-reach]
    jump = np.flatnonzero(np.abs(rise - np.median(rise)) > JUMP_RISE * line.height)
    if not len(jump):
        return [line]
    keep = np.ones(len(line.x), bool)
    for i in jump:
        keep[i:i + reach + 1] = False
    edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
    return [LineTrace(line.x[a:b], line.y[a:b], line.height)
            for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_RUN * line.height]


def _strip(ink, x, centre, half: int):
    """Ink around ``centre``, one column per ``x``: the line laid out flat."""
    import numpy as np

    rows = np.round(centre[None] + np.arange(-half, half + 1)[:, None]).astype(int)
    inside = (rows >= 0) & (rows < ink.shape[0])
    return (ink[np.clip(rows, 0, ink.shape[0] - 1), x[None]] & inside).astype(np.float32)


def fit_centre(ink, line: LineTrace):
    """The line's centre row per column, corrected so that its ink fits its mean profile."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d

    t = line.height
    half = int(STRIP_HALF * t) + 1
    strip = _strip(ink, line.x, line.y, half)
    mean = gaussian_filter1d(strip.sum(axis=1), 0.1 * t)
    pooled = uniform_filter1d(strip, max(3, int(FIT_WINDOW * t)), axis=1)
    shifts = np.arange(-int(FIT_SHIFT * t), int(FIT_SHIFT * t) + 1)
    at = np.arange(0, len(line.x), max(1, int(t)))
    centred = mean - mean.mean()
    fit = np.array([[np.dot(np.roll(pooled[:, j], -d), centred) for d in shifts] for j in at])
    offset = gaussian_filter1d(shifts[fit.argmax(axis=1)].astype(float), 1.0, mode="nearest")
    return line.y + np.interp(np.arange(len(line.x)), at, offset)


def straighten(ink, line: LineTrace):
    """The line laid out flat, as a ``(rows, columns)`` ink strip centred on it."""
    return _strip(ink, line.x, fit_centre(ink, line), int(STRIP_HALF * line.height) + 1)


def line_body(ink, lines: Sequence[LineTrace]) -> tuple[float | None, float]:
    """``(line body in px, share of pieces measured)`` over the lines of one page."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    from mole.prep.scale import _half_max_width

    widths, weights, tried = [], [], 0
    for line in lines:
        t, n = line.height, len(line.x)
        if line.x[-1] >= ink.shape[1]:          # rounding after a resample
            keep = line.x < ink.shape[1]
            line = LineTrace(line.x[keep], line.y[keep], t)
            n = len(line.x)
        if not n:
            continue
        strip = straighten(ink, line)
        centre = strip.shape[0] // 2
        near = np.flatnonzero(np.abs(np.arange(strip.shape[0]) - centre) <= PEAK_REACH * t)
        size = max(1, int(PIECE * t))
        for a in range(0, n - size // 2, size):
            tried += 1
            p = gaussian_filter1d(strip[:, a:a + size].sum(axis=1).astype(float),
                                  max(0.5, PROFILE_SMOOTH * t))
            if p[near].max() <= 0:
                continue
            width = _half_max_width(p, int(near[np.argmax(p[near])]), MAX_HALF * t)
            if width:
                widths.append(width)
                weights.append(size)
    if len(widths) < MIN_PIECES:
        return None, 0.0
    order = np.argsort(widths)
    cum = np.cumsum(np.asarray(weights, float)[order])
    body = float(np.asarray(widths)[order][np.searchsorted(cum, cum[-1] / 2)])
    return body, len(widths) / tried


def _release_cuda() -> None:
    """Hand cached GPU memory back: DocRes, next in line, needs nearly all of an 11 GB card."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LineFinder:
    """Traces the text lines of a page with the fine-tuned Manicule model."""

    def __init__(self, weights: str | Path | None = None, conf: float = 0.25,
                 device: str | None = None):
        import os

        from mole.prep.detect import manicule_weights_path

        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("text lines are found with Manicule, for flattening and for the "
                              "'straight' script size: pip install 'mole[detect]', or do "
                              "without it (--no-flatten --normalize-scale lines)") from e
        self.model = YOLO(str(manicule_weights_path(weights)))
        self.conf, self.device = conf, device

    def __call__(self, page) -> list[LineTrace]:
        r = self.model.predict(page.convert("RGB"), conf=self.conf, imgsz=640,
                               verbose=False, device=self.device)[0]
        masks = None if r.masks is None else r.masks.data.cpu().numpy() > 0.5
        _release_cuda()
        if masks is None:
            return []
        w, h = page.size
        mh, mw = masks.shape[1:]
        gain = min(mh / h, mw / w)              # page -> letterboxed mask pixels
        left, top = (mw - w * gain) / 2, (mh - h * gain) / 2
        traces: Iterable[LineTrace | None] = (
            trace_mask(m, gain, left, top, w)
            for m, c in zip(masks, r.boxes.cls.tolist()) if r.names[int(c)] == "TextLine")
        return [part for t in traces if t is not None for part in split_jumps(t)]


_FINDER: LineFinder | None = None


def find_lines(page) -> list[LineTrace]:
    """The page's text lines; the model is loaded once per process."""
    global _FINDER
    if _FINDER is None:
        _FINDER = LineFinder()
    return _FINDER(page)
