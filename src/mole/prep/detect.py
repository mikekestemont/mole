"""Text-zone detectors for `mole prep`.

Goal: given a page scan, find the bounding box of the MAIN handwritten text zone
so it can be cropped out (dropping rulers, colour charts, hands, bindings,
margins, running titles / marginalia).

Pluggable ``TextZoneDetector`` interface with three backends:

* ``ManiculeTextZoneDetector`` -- the default. Pierre Brochard's Manicule
  (YOLO26x-seg, CC0, Zenodo 21243273) fine-tuned on our own fragments, charters
  and codices. Draws one outline per text block; ~0.1 s/page on a GPU.
* ``HeuristicTextZoneDetector`` -- classical CV (ink-density geometry). Fast,
  CPU-only, deterministic, no heavy deps.
* ``YoloTextZoneDetector`` -- ``magistermilitum/YOLO_manuscripts`` (a
  manuscript-trained YOLOv11x-OBB, MIT). Semantic (knows Text vs Paratext vs
  Decoration), GPU-accelerated. Opt-in via the ``mole[detect]`` extra.

Heavy imports are lazy so ``import mole`` stays light.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

# YOLO-gen class FAMILIES that constitute the MAIN text zone. Matching is by
# family (the part before the first "_"), so "Text" covers {Text, Text_Main}.
# Everything else — Initial (drop capitals), Paratext (marginalia/headers),
# Decoration, Marks, Damage — stays EXCLUDED. Add a family here to include it.
# "MainZone" is the single class emitted by our own OBB fine-tunes (the name
# comes from the Label Studio config, see scripts/ls_to_yolo.py). It is safe in
# the default: no class of the off-the-shelf YOLO_manuscripts model is in that
# family, so listing it cannot change what the hub weights select — whereas
# leaving it out makes every locally fine-tuned checkpoint detect the zone
# perfectly and then fall back to the whole page on every single image.
# "TextRegion" is the block class of Manicule.
ZONE_FAMILIES: tuple[str, ...] = ("Text", "MainZone", "TextRegion")
DEFAULT_YOLO_REPO = "magistermilitum/YOLO_manuscripts"
DEFAULT_YOLO_WEIGHTS = "best.pt"
DEFAULT_METHOD = "manicule"
MANICULE_ENV = "MOLE_MANICULE_WEIGHTS"
MANICULE_FILE = "manicule-mk2.pt"
MANICULE_URL = ("https://github.com/mikekestemont/mole/releases/download/"
                "manicule-mk2/manicule-mk2.pt")
MANICULE_SHA256 = "6d92a3f500f083b738aa2e1c776ea22bbb8f959f82276dca2865f2b9c80c9c50"

BBox = tuple[int, int, int, int]  # (x0, y0, x1, y1), axis-aligned, pixel coords


@dataclass
class Detection:
    """One detected region."""

    bbox: BBox
    label: str
    score: float
    polygon: list[tuple[float, float]] | None = None  # outline or OBB corners, if available


@runtime_checkable
class TextZoneDetector(Protocol):
    """Anything that maps an image path to a list of :class:`Detection`."""

    name: str

    def detect(self, image_path: str | Path) -> list[Detection]: ...


def union_bbox(dets: list[Detection]) -> BBox | None:
    """Axis-aligned union of detection bounding boxes (``None`` if empty)."""
    if not dets:
        return None
    x0 = min(d.bbox[0] for d in dets)
    y0 = min(d.bbox[1] for d in dets)
    x1 = max(d.bbox[2] for d in dets)
    y1 = max(d.bbox[3] for d in dets)
    return (x0, y0, x1, y1)


def _family(label: str) -> str:
    """Top-level class family, e.g. 'Text_Main' -> 'Text', 'Initial_P_DropCapital' -> 'Initial'."""
    return label.split("_", 1)[0]


# ------------------------------------------------------------- zone quality
def box_iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two axis-aligned boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def text_coverage(pred: BBox, truth: BBox) -> float:
    """Fraction of the TRUE text box retained by ``pred``.

    THE metric for this task, because the costs are asymmetric: a zone that
    includes extra background is nearly free (the contrast foreground filter
    discards blank parchment anyway), while a zone that clips text destroys
    writer signal that no downstream stage can recover. Optimise coverage first
    and tightness second — never the reverse, and never IoU alone, which
    averages the two failure modes into one number and hides which occurred.
    """
    ix0, iy0 = max(pred[0], truth[0]), max(pred[1], truth[1])
    ix1, iy1 = min(pred[2], truth[2]), min(pred[3], truth[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_t = max(0, truth[2] - truth[0]) * max(0, truth[3] - truth[1])
    return inter / area_t if area_t else 0.0


def excess_area(pred: BBox, truth: BBox) -> float:
    """Predicted area as a multiple of the true area (1.0 = perfectly tight)."""
    area_p = max(0, pred[2] - pred[0]) * max(0, pred[3] - pred[1])
    area_t = max(0, truth[2] - truth[0]) * max(0, truth[3] - truth[1])
    return area_p / area_t if area_t else 0.0


def pad_bbox(b: BBox, padding: int, width: int = 0, height: int = 0) -> BBox:
    """Grow a box by ``padding`` px, clamped to the image when size is known."""
    x0, y0, x1, y1 = b
    x0, y0 = max(0, x0 - padding), max(0, y0 - padding)
    x1 = min(width, x1 + padding) if width else x1 + padding
    y1 = min(height, y1 + padding) if height else y1 + padding
    return (x0, y0, x1, y1)


def effective_padding(padding: int, padding_frac: float, image_size: tuple[int, int]) -> int:
    """Resolve absolute and size-relative padding into one pixel amount.

    Takes the LARGER of the two, so ``padding`` is a floor in px and
    ``padding_frac`` (a share of the SHORT side) is what scales with the page.
    A corpus of mixed provenance easily spans an order of magnitude in
    resolution — Fragmentarium fragments run 509 to 6640 px on the short side —
    and one absolute value cannot serve both ends: it either clips text off the
    large scans or swallows the small ones whole. The short side is the
    reference because that is the dimension a text block is usually tight
    against.
    """
    w, h = image_size
    short = min(w, h)
    if padding_frac > 0 and short > 0:
        return max(padding, round(padding_frac * short))
    return padding


def main_text_zone(dets: list[Detection], families: tuple[str, ...] = ZONE_FAMILIES,
                   image_size: tuple[int, int] = (0, 0), padding: int = 0,
                   padding_frac: float = 0.0) -> BBox | None:
    """Union of detections whose class FAMILY is in ``families``, padded + clipped.

    ``padding`` is in pixels; ``padding_frac`` pads by a share of the image's
    short side instead when that comes out larger (see :func:`effective_padding`).

    Returns ``None`` when no in-family region was found (caller decides whether to
    fall back to the whole page).
    """
    # Case-insensitive: class-name casing is a convention of whoever trained the
    # weights, not semantics. A detector fine-tuned locally may well emit "text"
    # where YOLO_manuscripts emits "Text", and a case-sensitive match would drop
    # every detection and silently fall back to whole-page on every image.
    wanted = {f.lower() for f in families}
    text = [d for d in dets if _family(d.label).lower() in wanted]
    box = union_bbox(text)
    if box is None:
        return None
    # image_size 0 means "unknown", so don't clamp — clamping to 0 would collapse
    # the box to (x0, y0, 0, 0). prep_folder always passes img.size; anything that
    # doesn't (a scoring harness, a notebook) used to get a silently zeroed zone.
    w, h = image_size
    return pad_bbox(box, effective_padding(padding, padding_frac, image_size), w, h)


# --------------------------------------------------------------------------- #
class HeuristicTextZoneDetector:
    """Classical ink-density text-block detector (no learned weights).

    Sauvola-style adaptive threshold -> ink mask -> morphological closing ->
    largest dense connected component -> bounding box. Labels the result
    ``Text_Main`` so it plugs into the same zone logic as the YOLO backend.
    """

    name = "heuristic"

    def __init__(self, close_frac: float = 0.02, min_area_frac: float = 0.02, **_ignored):
        # **_ignored swallows yolo-only kwargs (conf/device) so the two backends
        # share one call signature from the CLI.
        self.close_frac = close_frac
        self.min_area_frac = min_area_frac

    def detect(self, image_path: str | Path) -> list[Detection]:
        import numpy as np
        from scipy import ndimage

        from mole.data.patches import load_rgb

        gray = np.asarray(load_rgb(image_path).convert("L"), dtype=np.float32)
        h, w = gray.shape

        # Adaptive threshold: ink is darker than a local mean by a margin.
        win = max(15, (int(min(h, w) * 0.05) | 1))  # odd window ~5% of short side
        local_mean = ndimage.uniform_filter(gray, size=win)
        ink = gray < (local_mean - 10.0)

        # Close gaps so words/lines merge into blocks.
        k = max(3, int(min(h, w) * self.close_frac))
        ink = ndimage.binary_closing(ink, structure=np.ones((k, k)))

        labels, n = ndimage.label(ink)
        if n == 0:
            return []
        # Largest component by pixel count (background label 0 excluded).
        sizes = ndimage.sum(np.ones_like(labels), labels, index=range(1, n + 1))
        biggest = int(np.argmax(sizes)) + 1
        if sizes[biggest - 1] < self.min_area_frac * h * w:
            return []
        ys, xs = np.where(labels == biggest)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        score = float(sizes[biggest - 1] / (h * w))
        return [Detection(bbox=bbox, label="Text_Main", score=score)]


class YoloTextZoneDetector:
    """YOLO-gen (``magistermilitum/YOLO_manuscripts``) text-zone detector.

    Loads the MIT-licensed manuscript YOLOv11x-OBB with plain ``ultralytics``
    (weights fetched once from the HF hub and cached). Returns all detected
    regions; :func:`main_text_zone` filters to the text classes.
    """

    name = "yolo"

    def __init__(self, repo: str = DEFAULT_YOLO_REPO, weights: str = DEFAULT_YOLO_WEIGHTS,
                 conf: float = 0.25, device: str | None = None):
        # Silence OpenCV/libtiff "unknown field" warnings from proprietary camera
        # TIFF tags (harmless: pixels read fine). OpenCV reads this env var when it
        # is first imported, so set it BEFORE importing ultralytics (which pulls cv2).
        import os

        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        # Quiet the "unauthenticated requests to the HF Hub" info line (harmless:
        # the weights are public and cached after the first download).
        try:
            from huggingface_hub.utils import logging as _hf_logging

            _hf_logging.set_verbosity_error()
        except Exception:
            pass

        # A local .pt (a detector fine-tuned on this corpus, see
        # scripts/train_zone_detector.py) short-circuits the hub download.
        # `weights` is ambiguous by design: DEFAULT_YOLO_WEIGHTS is the bare hub
        # filename "best.pt", and a local checkpoint is *also* usually named
        # best.pt. So a missing file must NOT quietly become a hub lookup — that
        # turns a typo into a 404 about someone else's repository.
        local = Path(weights)
        looks_local = local.is_absolute() or os.sep in str(weights) or local.is_file()
        if looks_local:
            if not local.is_file():
                raise FileNotFoundError(
                    f"--yolo-weights {weights!r} looks like a local checkpoint but "
                    f"does not exist (resolved: {local.resolve()}). If a training "
                    f"run is still going, its best.pt appears only after the first "
                    f"validation; check <project>/<name>/weights/. To use the "
                    f"off-the-shelf model instead, omit the weights argument.")
            weight_path = str(local)
            self.model_id = f"local:{local}"
        else:
            weight_path = hf_hub_download(repo_id=repo, filename=weights)
            self.model_id = f"{repo}:{weights}"
        self.model = YOLO(weight_path)
        self.conf = conf
        self.device = device

    def detect(self, image_path: str | Path) -> list[Detection]:
        import numpy as np

        from mole.data.patches import load_rgb

        # Feed a PIL-decoded array (not the path): ultralytics' cv2 loader stacks
        # mismatched multi-frame TIFF frames and crashes, and this keeps the
        # detector's pixel space identical to mole's window sampling. cv2 wants BGR.
        rgb = np.asarray(load_rgb(image_path))
        res = self.model.predict(rgb[:, :, ::-1], conf=self.conf, verbose=False,
                                 device=self.device)
        if not res:
            return []
        r = res[0]
        names = r.names
        dets: list[Detection] = []

        obb = getattr(r, "obb", None)
        if obb is not None and len(obb) > 0:
            corners = obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
            cls = obb.cls.cpu().numpy()
            conf = obb.conf.cpu().numpy()
            for pts, c, s in zip(corners, cls, conf):
                xs, ys = pts[:, 0], pts[:, 1]
                bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                dets.append(Detection(bbox, names[int(c)], float(s),
                                      polygon=[(float(x), float(y)) for x, y in pts]))
            return dets

        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            for (x0, y0, x1, y1), c, s in zip(xyxy, cls, conf):
                dets.append(Detection((int(x0), int(y0), int(x1), int(y1)),
                                      names[int(c)], float(s)))
        return dets


def manicule_weights_path(weights: str | Path | None = None, *, download: bool = True) -> Path:
    """Local path of the Manicule weights, fetching them on first use.

    Order: ``weights``, then ``$MOLE_MANICULE_WEIGHTS`` (both may be your own
    fine-tune), then the cache (``~/.cache/mole/manicule/``). The cached file is
    checked against :data:`MANICULE_SHA256`.
    """
    import os

    from mole.prep.docres import _sha256

    given = weights or os.environ.get(MANICULE_ENV)
    if given:
        path = Path(given).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Manicule weights not found at {path}")
        return path
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = base / "mole" / "manicule" / MANICULE_FILE
    if path.is_file():
        if _sha256(path) != MANICULE_SHA256:
            raise RuntimeError(f"Manicule weights at {path} fail the SHA-256 check "
                               f"(expected {MANICULE_SHA256[:12]}…); delete the file to refetch")
        return path
    if not download:
        raise FileNotFoundError(
            f"Manicule weights not found at {path}. Point ${MANICULE_ENV} or "
            f"--manicule-weights to a local copy.")
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    print(f"[mole] manicule: fetching weights (142 MB) from {MANICULE_URL}")
    urllib.request.urlretrieve(MANICULE_URL, part)  # noqa: S310 - fixed https URL
    if _sha256(part) != MANICULE_SHA256:
        part.unlink(missing_ok=True)
        raise RuntimeError("downloaded Manicule weights fail the SHA-256 check; nothing kept")
    part.replace(path)
    return path


def merge_block(masks, line_height: float):
    """Outline (in mask pixels) of one text block: its region and line masks, closed.

    Manicule labels each pixel once, so a TextRegion mask has holes where its lines
    are; the block is the union of both, with the gaps between lines closed.
    """
    import cv2
    import numpy as np

    k = int(line_height * 1.5) | 1
    m = np.pad(np.asarray(masks).any(0).astype(np.uint8), k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))[k:-k, k:-k]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)[:, 0].astype(float)
    return outline if len(outline) > 2 else None


class ManiculeTextZoneDetector:
    """Text blocks from the fine-tuned Manicule segmentation model.

    Returns one ``TextRegion`` detection per block (column, charter, ...) with its
    outline in ``polygon``; the lines are only used to complete the outline.
    """

    name = "manicule"

    def __init__(self, weights: str | Path | None = None, conf: float = 0.25,
                 device: str | None = None):
        import os

        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        path = manicule_weights_path(weights)
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.model_id = f"manicule:{path.name}"
        self.conf = conf
        self.device = device

    def detect(self, image_path: str | Path) -> list[Detection]:
        import numpy as np

        from mole.data.patches import load_rgb

        img = load_rgb(image_path)
        r = self.model.predict(img, conf=self.conf, verbose=False, device=self.device)[0]
        if r.masks is None:
            return []
        w, h = img.size
        masks = r.masks.data.cpu().numpy() > 0.5
        mh, mw = masks.shape[1:]
        gain = min(mh / h, mw / w)  # page -> letterboxed mask pixels
        left, top = (mw - w * gain) / 2, (mh - h * gain) / 2
        names = [r.names[int(c)] for c in r.boxes.cls]
        xywh, xyxy = r.boxes.xywh.cpu().numpy(), r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        lines = [i for i, n in enumerate(names) if n == "TextLine"]
        regions = [i for i, n in enumerate(names) if n == "TextRegion"]

        dets: list[Detection] = []
        for i in regions or [None]:  # lines without any region: one block
            if i is None:
                own = lines
            else:
                x0, y0, x1, y1 = xyxy[i]
                own = [j for j in lines if x0 <= xywh[j][0] <= x1 and y0 <= xywh[j][1] <= y1]
            members = own + ([i] if i is not None else [])
            if not members:
                continue
            height = float(np.median([xywh[j][3] for j in own])) * gain if own else 9 * gain
            outline = merge_block(masks[members], height)
            if outline is None:
                continue
            xs = np.clip((outline[:, 0] - left) / gain, 0, w)
            ys = np.clip((outline[:, 1] - top) / gain, 0, h)
            dets.append(Detection(
                bbox=(int(xs.min()), int(ys.min()), int(np.ceil(xs.max())), int(np.ceil(ys.max()))),
                label="TextRegion", score=float(conf[i] if i is not None else conf[own].mean()),
                polygon=[(float(x), float(y)) for x, y in zip(xs, ys)]))
        return dets


def get_detector(method: str = DEFAULT_METHOD, **kwargs) -> TextZoneDetector:
    """Factory: ``method`` in ``{"manicule", "yolo", "heuristic"}``."""
    method = method.lower()
    if method == "manicule":
        return ManiculeTextZoneDetector(**kwargs)
    if method == "yolo":
        return YoloTextZoneDetector(**kwargs)
    if method == "heuristic":
        return HeuristicTextZoneDetector(**kwargs)
    raise ValueError(f"Unknown detector method {method!r}; choose 'manicule', 'yolo' or 'heuristic'.")
