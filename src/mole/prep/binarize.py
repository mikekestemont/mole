"""Adaptive binarization for `mole prep` (Sauvola), with optional scale normalization.

Sauvola local thresholding is the historical-document standard: it adapts the
threshold per pixel from the local mean/std, so it survives the uneven
illumination and stains of camera photos where a global Otsu threshold fails.

By default a **percentile stretch** runs on the grayscale page first (interior
p2→20, p98→255; :mod:`mole.prep.stretch`). That is a per-page linear fit, so a
washed plate and a dark scan land in the same ink/paper range before the
local threshold sees them. Already-bitonal pages are skipped.

Output is conventional **black ink on white** (so no `--invert` is needed
downstream and Raven's intensity foreground filter works). Binarized copies are
written once (cache-friendly) rather than recomputed per window at load. A QC
contact sheet shows original vs. binarized so the window/`k` params can be tuned
before committing to a whole collection.

``normalize_scale`` additionally resamples each page so its **script module** is
constant across the corpus (:mod:`mole.prep.scale`) — the page is measured on
its binarization, but resampled from the *grayscale* original and re-binarized,
which is the only way to avoid aliasing bitonal strokes. The Sauvola window is
scaled along with the page so thresholding sees the same amount of *script* it
would have at the original resolution.

``flatten`` first lays the writing out level (:mod:`mole.prep.flatten`): the page is
warped along its text lines before it is resampled and thresholded, so its pixels are
still thresholded only once. How bent each page was goes to ``<out_dir>/flatten.csv``.

``mask_background`` paints over whatever is not parchment before anything else happens and
keeps only the text blocks afterwards (:mod:`mole.prep.parchment`), for fragments on a
mount; see ``<out_dir>/mask.csv``.

``method="docres"`` thresholds the same grey page with DocRes instead
(:mod:`mole.prep.docres`), a learned binarizer that removes parchment grain, stains
and dark edges that Sauvola keeps. It can also drop most of the ink on pale or
heavily stained pages, so Sauvola still runs on every page: it measures the script
module, and its bitmap is kept wherever DocRes retains less than ``docres_min_ink``
of Sauvola's ink (inside the text zone when one is known). Every page's choice is
recorded in ``<out_dir>/binarize.csv``.

Implemented with scipy (already a mole dependency) — no scikit-image needed.
"""

from __future__ import annotations

import base64
import io
import os
import random
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
METHODS = ("sauvola", "docres")
DOCRES_MIN_INK = 0.3  # keep Sauvola where DocRes retains less than this share of its ink
BINARIZE_LOG = "binarize.csv"
FLATTEN_LOG = "flatten.csv"
MASK_LOG = "mask.csv"
QC_MAX_ROWS = 40      # a full-run QC sheet shows at most this many evenly-spaced rows


def sauvola_threshold(gray, window: int = 25, k: float = 0.2, r: float = 128.0):
    """Per-pixel Sauvola threshold ``t = m * (1 + k*(s/R - 1))``.

    ``gray`` is a float array in ``[0, 255]``; ``window`` is the (odd) local
    window in px; larger ``k`` thresholds more aggressively (thinner ink).
    """
    import numpy as np
    from scipy.ndimage import uniform_filter

    mean = uniform_filter(gray, window, mode="reflect")
    mean_sq = uniform_filter(gray * gray, window, mode="reflect")
    std = np.sqrt(np.clip(mean_sq - mean * mean, 0.0, None))
    return mean * (1.0 + k * (std / r - 1.0))


def downscale_max_side(pil_img, max_side: int | None):
    """Downscale ``pil_img`` so its longest side is ``<= max_side`` (never upsample).

    Camera photos routinely carry far more resolution than writer retrieval needs
    (e.g. 45 MP), which only slows the CPU-bound aug pipeline. Capping here, once,
    into the cached binarized copy removes that waste for every downstream pass.
    Uses LANCZOS (high-quality) and is a no-op when the image is already smaller.
    """
    if not max_side:
        return pil_img
    from PIL import Image

    w, h = pil_img.size
    longest = max(w, h)
    if longest <= max_side:
        return pil_img
    scale = max_side / longest
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    return pil_img.resize(new, Image.LANCZOS)


def _prepared_gray(pil_img, stretch: bool, stretch_mask=None):
    """The uint8 grey page both binarizers threshold (percentile-stretched by default)."""
    import numpy as np

    from mole.prep.stretch import stretch_gray

    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    if stretch:
        gray, _ = stretch_gray(gray, stretch_mask)
    return gray


def binarize_image(pil_img, method: str = "sauvola", window: int = 25, k: float = 0.2,
                   max_side: int | None = None, stretch: bool = True,
                   stretch_mask=None, docres=None):
    """Return a black-ink-on-white PIL ``L`` image for ``pil_img``.

    If ``max_side`` is set, the image is downscaled (longest side, never upsampled)
    *before* thresholding, so the Sauvola window operates at the final resolution.

    ``stretch`` (default on) applies a robust percentile contrast stretch on the
    grayscale page *before* Sauvola: interior p2→20, p98→255. Faint camera plates
    get a usable ink/paper gap; already-bitonal pages are skipped. ``stretch_mask``
    is an optional boolean array (text-zone interior) used only to *estimate* the
    percentiles; the linear map is applied to the whole page.

    ``method="docres"`` runs DocRes on the same grey page (``docres``: a loaded
    :class:`mole.prep.docres.DocResBinarizer`, else one is loaded). This is DocRes
    alone; the Sauvola fallback lives in :func:`binarize_folder`.
    """
    import numpy as np
    from PIL import Image

    if method not in METHODS:
        raise ValueError(f"unknown binarization method {method!r} (one of {METHODS})")
    pil_img = downscale_max_side(pil_img, max_side)
    gray = _prepared_gray(pil_img, stretch, stretch_mask)
    if method == "docres":
        if docres is None:
            from mole.prep.docres import DocResBinarizer
            docres = DocResBinarizer()
        return Image.fromarray(docres(gray), mode="L")
    gray_f = gray.astype(np.float32)
    thresh = sauvola_threshold(gray_f, window=window, k=k)
    binary = np.where(gray_f > thresh, 255, 0).astype(np.uint8)  # bg white, ink black
    return Image.fromarray(binary, mode="L")


def _thumb_b64(pil_img, box: int = 200) -> str:
    im = pil_img.convert("RGB").copy()
    im.thumbnail((box, box))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def _ink_detail_crop(binary, box: int = 480):
    """A native-resolution square crop centred on the ink.

    Whole-page thumbnails hide broken/merged strokes; this 1:1 window is what the
    ``--max-side`` cap and Sauvola params should actually be judged on.
    """
    import numpy as np

    arr = np.asarray(binary)  # 'L': 0 = ink (black), 255 = background (white)
    h, w = arr.shape
    ys, xs = np.nonzero(arr < 128)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(xs) else (h // 2, w // 2)
    x0 = 0 if w <= box else max(0, min(cx - box // 2, w - box))
    y0 = 0 if h <= box else max(0, min(cy - box // 2, h - box))
    return binary.crop((x0, y0, min(w, x0 + box), min(h, y0 + box)))


def _detail_b64(pil_img) -> str:
    """PNG-encode a bitonal crop at native pixels (PNG keeps sharp edges; JPEG mushes them)."""
    buf = io.BytesIO()
    pil_img.convert("L").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _carry_labels(input_dir: Path, out_dir: Path) -> int:
    """Copy ``labels.csv`` into the binarized dataset, rewriting each image's
    extension to ``.png`` so basenames match the binarized files.

    Binarization writes ``<stem>.png`` for every image, but eval/viz/train match
    labels on the EXACT basename (extension included) — so a copied-verbatim
    ``labels.csv`` (still ``.jpg``/``.tif``) would match nothing. Only the
    extension is rewritten; every other column is preserved. Zones.json is
    deliberately NOT carried: its coordinates are in the original resolution and
    would be wrong after ``--max-side`` rescaling. Returns the row count (0 if no
    labels.csv).
    """
    import csv

    src = input_dir / "labels.csv"
    if not src.is_file():
        return 0
    with src.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        rows = list(reader)
    if "filename" in fields:
        for r in rows:
            fn = (r.get("filename") or "").strip()
            if fn:
                r["filename"] = Path(fn).stem + ".png"
    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _odd(value: float, minimum: int = 3) -> int:
    """Nearest odd integer >= ``minimum`` (Sauvola wants an odd window)."""
    return max(minimum, int(round(value)) | 1)


def resolve_scale_target(input_dir: Path, target: float | None, *, method: str,
                         max_side: int | None, window: int, k: float,
                         sample: int) -> tuple[float, str]:
    """The module every page will be resampled to, and where it came from.

    An explicit target is used as given (that is how a second corpus is brought
    into an existing space). Otherwise it is measured from this corpus itself —
    over a deterministic sample, since a median converges long before the last
    page.
    """
    from mole.prep.scale import measure_corpus

    if target:
        return float(target), "given"
    scan = measure_corpus(input_dir, sample=sample, method=method, binarize="auto",
                          max_side=max_side, sauvola_window=window, sauvola_k=k,
                          reuse_manifest=False)
    if not scan.median:
        raise RuntimeError(
            f"could not measure a script module anywhere in {input_dir} "
            f"({scan.n_failed} pages tried) — pass an explicit target instead")
    return scan.median, f"auto:{scan.n_measured} pages"


def binarize_folder(input_dir: str | Path, out_dir: str | Path, *, method: str = "sauvola",
                    window: int = 25, k: float = 0.2, max_side: int | None = None,
                    sample: int | None = None, qc_html: str | Path | None = None,
                    normalize_scale: str = "none", target_module: float | None = None,
                    flatten: bool = False, mask_background: bool = False,
                    scale_sample: int | None = None, stretch: bool = True,
                    docres_min_ink: float = DOCRES_MIN_INK,
                    docres_weights: str | Path | None = None):
    """Binarize every image in ``input_dir`` into ``out_dir`` (same filenames as PNG).

    ``max_side`` optionally caps the longest side (downscale-before-threshold, never
    upsample) to strip wasteful resolution. ``sample`` limits to N random images (a
    quick QC preview, writes nothing to ``out_dir`` unless you run the full pass).

    ``stretch`` (default True) percentile-stretches grayscale before Sauvola
    (p2→20, p98→255; skipped on bitonal pages). When ``zones.json`` is present,
    percentiles are estimated inside the text-zone bbox.

    ``normalize_scale`` (``"straight"`` recommended; see :mod:`mole.prep.scale`)
    additionally resamples each page to a constant script module: ``target_module``
    px, or the corpus's own median if not given. Every page's module before and
    after is recorded in ``<out_dir>/scale.json``, which is both the provenance and
    the evidence that the scales collapsed.

    ``flatten`` warps each page so that its text lines run level (needs the Manicule
    detector); pages without usable lines stay as they are.

    ``mask_background`` keeps only the writing on parchment: mount, torn edges, holes and
    the space between columns become background. Text blocks come from ``zones.json`` when
    it has outlines, else they are detected. Pages without a text block stay as they are.

    ``method="docres"`` binarizes the final grey page (after any resampling) with
    DocRes, keeping the Sauvola bitmap where DocRes retains less than
    ``docres_min_ink`` of Sauvola's ink; the module is always measured on Sauvola.
    The per-page choice goes to ``<out_dir>/binarize.csv``. ``docres_weights``
    overrides where the weights come from (see :mod:`mole.prep.docres`).

    Returns the per-image records.
    """
    from mole.data.patches import load_rgb  # robust loader (multi-frame TIFF etc.)
    from mole.data.zones import find_zones, load_zones
    from mole.prep import scale as _scale
    from mole.prep.flatten import trusted
    from mole.prep.stretch import bbox_mask
    from mole.progress import track

    if method not in METHODS:
        raise ValueError(f"unknown binarization method {method!r} (one of {METHODS})")
    input_dir, out_dir = Path(input_dir), Path(out_dir)
    files = sorted(p for p in input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"no images in {input_dir}")
    preview = sample is not None
    if preview:
        random.seed(0)
        files = random.sample(files, min(sample, len(files)))
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    normalizing = normalize_scale != "none"
    target, target_source = None, ""
    if normalizing:
        if normalize_scale not in _scale.METHODS:
            raise ValueError(f"normalize_scale must be 'none' or one of {_scale.METHODS}, "
                             f"got {normalize_scale!r}")
        target, target_source = resolve_scale_target(
            input_dir, target_module, method=normalize_scale, max_side=max_side,
            window=window, k=k, sample=scale_sample or _scale.DEFAULT_SAMPLE)
        print(f"[mole] scale: normalizing to a {target:.1f}px script module ({target_source})")
    zpath = find_zones(input_dir)
    zones = load_zones(zpath) if zpath else None
    masker = _Masker(zones) if mask_background else None
    docres = None
    if method == "docres":
        from mole.prep.docres import DocResBinarizer
        docres = DocResBinarizer(docres_weights)
        print(f"[mole] docres: on {docres.device}; Sauvola kept where DocRes retains "
              f"< {docres_min_ink:.0%} of its ink")

    # Only keep the (heavy) orig/binary images for the rows the QC sheet will show:
    # a full 841-row contact sheet is unscrollable, slow to build, and would hold every
    # full-res original in RAM. A --sample run shows all; a full run shows an evenly-
    # spaced subset of at most QC_MAX_ROWS so it's representative of the whole corpus.
    qc_rows = set(range(len(files)))
    if qc_html and not preview and len(files) > QC_MAX_ROWS:
        step = len(files) / QC_MAX_ROWS
        qc_rows = {int(i * step) for i in range(QC_MAX_ROWS)}

    records = []
    manifest = _scale.ScaleManifest()
    for i, p in enumerate(track(files, "Binarizing", unit="img")):
        orig = load_rgb(p)
        capped = downscale_max_side(orig, max_side)
        zone = _scale.zone_for(zones, p.name, capped.size)
        mask = bbox_mask(capped.size[::-1], zone) if stretch else None
        clean = masker(p, capped, orig.size) if masker else None
        keep = None
        if clean is not None:
            capped, keep, mask = clean.image, clean.keep, clean.keep
            zone = _box(keep) or zone
        binary = binarize_image(capped, window=window, k=k,
                                stretch=stretch, stretch_mask=mask)
        final_img, final_mask = capped, mask
        rec = {"src": p, "dst": out_dir / f"{p.stem}.png", "orig_size": orig.size,
               "final_size": binary.size, "stretched": bool(stretch)}
        if keep is not None:
            binary = _blank(binary, keep)
            rec.update(parchment=clean.parchment is not None, text_on_parchment=clean.kept)
        flat, valid = (_flatten(capped, binary) if flatten else None), None
        if flat is not None:
            final_img = flat.image
            final_mask = flat.valid if mask is None else flat.warp_mask(mask)
            rec.update(bend_before=flat.bend_before, bend_after=flat.bend_after)
        est, factor = None, 1.0
        if normalizing:
            est = _scale.estimate_module(binary, zone, method=normalize_scale, source=capped)
            factor = _scale.scale_factor(est.module, target, _scale.clamp_for(normalize_scale))
            if est.module is None or abs(factor - 1.0) < _scale.RESIZE_EPS:
                factor = 1.0
        if flat is not None or factor != 1.0:
            # Warp and resample the GRAYSCALE original and threshold again: doing it to a
            # bitonal image aliases its strokes. The Sauvola window rides along with the
            # page so it still spans the same amount of script.
            size = final_img.size
            final_img = _scale.resample(final_img, factor)
            final_mask = _resized(final_mask, size, final_img.size)
            binary = binarize_image(final_img, window=_odd(window * factor), k=k,
                                    stretch=stretch, stretch_mask=final_mask)
            if flat is not None:
                valid = trusted(flat.valid, final_img.size)
                binary = _blank(binary, valid)
            if keep is not None:
                binary = _blank(binary, final_mask)
        rec["final_size"] = binary.size
        if normalizing:
            out_est = est
            if flat is not None or factor != 1.0:
                rzone = _scale.scaled_zone(zone, factor) if flat is None else _box(final_mask)
                if normalize_scale == "straight" and flat is not None:
                    out_module = _module_on_lines(binary, flat.lines, factor, rzone)
                    out_est = _scale.ModuleEstimate(out_module, method="straight")
                else:
                    out_est = _scale.estimate_module(
                        binary, rzone, method=normalize_scale, source=final_img,
                        lines=None if est.lines is None else [t.scaled(factor) for t in est.lines])
            rec.update(module=est.module, scale=factor, module_out=out_est.module)
            manifest.images[rec["dst"].name] = _scale.ScaleEntry(
                module=est.module, scale=factor, size=binary.size, pitch=est.pitch,
                confidence=round(est.confidence, 3), module_out=out_est.module)
        if docres is not None:
            binary = _docres_or_sauvola(rec, binary, final_img, final_mask, docres,
                                        stretch=stretch, min_ink=docres_min_ink)
            if valid is not None:
                binary = _blank(binary, valid)
            if keep is not None:
                binary = _blank(binary, final_mask)
        if not preview:
            binary.save(rec["dst"])
        if qc_html and i in qc_rows:            # retain images only for QC-shown rows
            rec["orig"], rec["binary"] = orig, binary
        records.append(rec)

    if not preview:
        _carry_labels(input_dir, out_dir)
        if docres is not None:
            _write_binarize_log(out_dir / BINARIZE_LOG, records)
        if flatten:
            _write_flatten_log(out_dir / FLATTEN_LOG, records)
        if mask_background:
            _write_mask_log(out_dir / MASK_LOG, records)
        if normalizing:
            manifest.meta = _scale.scale_meta(
                target, normalize_scale, target_source,
                **_collapse_stats(records), max_side=max_side or None)
            _scale.save_scale(out_dir / _scale.SCALE_FILENAME, manifest)
    if qc_html:
        shown = [r for r in records if "orig" in r]
        _write_qc(shown, Path(qc_html), method, window, k, max_side, preview,
                  total=len(records), scale_target=target,
                  scale_stats=_collapse_stats(records) if normalizing else None,
                  stretch=stretch)
    for r in records:                            # free the images we kept for QC
        r.pop("orig", None)
        r.pop("binary", None)
    return records


class _Masker:
    """Cleans pages for ``mask_background``: finds the text blocks, then the parchment."""

    def __init__(self, zones):
        from mole.prep.parchment import ParchmentFinder

        self.zones, self.finder, self.detector = zones, ParchmentFinder(), None

    def outlines(self, path: Path, size: tuple[int, int], orig: tuple[int, int]):
        entry = self.zones.images.get(path.name) if self.zones else None
        found = [d[6] for d in entry.detections if len(d) > 6] if entry else []
        if found:
            orig = tuple(entry.size)
        else:
            if self.detector is None:
                from mole.prep.detect import ManiculeTextZoneDetector
                self.detector = ManiculeTextZoneDetector()
            found = [d.polygon for d in self.detector.detect(path) if d.polygon]
        sx, sy = size[0] / orig[0], size[1] / orig[1]
        return [[(x * sx, y * sy) for x, y in o] for o in found]

    def __call__(self, path: Path, page, orig: tuple[int, int]):
        from mole.prep.parchment import clean_page

        return clean_page(page, self.outlines(path, page.size, orig), self.finder)


def _write_mask_log(path: Path, records: list[dict]) -> None:
    """Per page: was text found, was parchment found, how much of the text area lies on it."""
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "text_found", "mount_painted", "text_on_parchment"])
        for r in records:
            done = "parchment" in r
            w.writerow([r["dst"].name, int(done), int(r.get("parchment", False)),
                        round(r["text_on_parchment"], 3) if done else ""])


def _flatten(page, binary):
    """``page`` flattened along its text lines, or ``None`` if there are none to go by."""
    from mole.prep import lines
    from mole.prep.flatten import flatten_page
    from mole.prep.scale import _line_page, ink_mask

    ink = ink_mask(binary)
    return flatten_page(page, ink, lines.find_lines(_line_page(page, ink)))


def _resized(mask, size: tuple[int, int], new: tuple[int, int]):
    """A page mask carried through a resample of the page from ``size`` to ``new``."""
    import numpy as np
    from PIL import Image

    if mask is None or size == new:
        return mask
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(new, Image.NEAREST)) > 0


def _blank(binary, valid):
    """``binary`` with everything outside ``valid`` turned into white background."""
    import numpy as np
    from PIL import Image

    return Image.fromarray(np.where(valid, np.asarray(binary), 255).astype(np.uint8), mode="L")


def _box(mask) -> tuple[int, int, int, int] | None:
    """Bounding box of a page mask."""
    import numpy as np

    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1) if len(xs) else None


def _module_on_lines(binary, lines, factor: float, box) -> float | None:
    """Line body on a flattened page, over the lines whose middle lies inside ``box``."""
    from mole.prep.lines import line_body
    from mole.prep.scale import ink_mask

    lines = [ln.scaled(factor) for ln in lines]
    if box is not None:
        lines = [ln for ln in lines if box[0] <= ln.x[len(ln.x) // 2] < box[2]
                 and box[1] <= ln.y[len(ln.y) // 2] < box[3]]
    return line_body(ink_mask(binary), lines)[0]


def _write_flatten_log(path: Path, records: list[dict]) -> None:
    """Which pages were flattened, and how far their lines drifted before and after."""
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "flattened", "bend_before", "bend_after"])
        for r in records:
            done = "bend_before" in r
            w.writerow([r["dst"].name, int(done), round(r["bend_before"], 2) if done else "",
                        round(r["bend_after"], 2) if done else ""])


def _docres_or_sauvola(rec: dict, sauvola, page, zone_mask, docres, *, stretch: bool,
                       min_ink: float):
    """DocRes's bitmap for ``page``, or the Sauvola one where DocRes lost the ink.

    Ink shares are taken inside the text zone when one is known (mounts and rulers
    outside it say nothing about the script). The decision is stored in ``rec``.
    """
    import numpy as np
    from PIL import Image

    doc = docres(_prepared_gray(page, stretch, zone_mask))
    sau = np.asarray(sauvola)
    region = zone_mask if zone_mask is not None else np.ones(doc.shape, bool)
    n = max(1, int(region.sum()))
    ink_s = float(((sau == 0) & region).sum()) / n
    ink_d = float(((doc == 0) & region).sum()) / n
    ratio = ink_d / ink_s if ink_s > 0 else 1.0
    kept = "docres" if ratio >= min_ink else "sauvola"
    rec.update(binarizer=kept, ink_sauvola=round(ink_s, 4), ink_docres=round(ink_d, 4),
               ink_ratio=round(ratio, 3))
    return Image.fromarray(doc, mode="L") if kept == "docres" else sauvola


def _write_binarize_log(path: Path, records: list[dict]) -> None:
    """Which binarizer each page kept, with the ink shares the choice rests on."""
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "binarizer", "ink_sauvola", "ink_docres", "ink_ratio"])
        for r in records:
            w.writerow([r["dst"].name, r.get("binarizer", ""), r.get("ink_sauvola", ""),
                        r.get("ink_docres", ""), r.get("ink_ratio", "")])


def _collapse_stats(records: list[dict]) -> dict:
    """Corpus module before vs after — the scale-collapse evidence, in one dict."""
    import numpy as np

    before = [r["module"] for r in records if r.get("module")]
    after = [r["module_out"] for r in records if r.get("module_out")]
    from mole.prep.scale import RESIZE_EPS

    stats: dict = {"pages": len(records), "measured": len(before),
                   "unmeasurable": len(records) - len(before),
                   "rescaled": sum(1 for r in records
                                   if abs(r.get("scale", 1.0) - 1.0) >= RESIZE_EPS)}
    for name, values in (("before", before), ("after", after)):
        if values:
            v = np.asarray(values, dtype=float)
            med = float(np.median(v))
            stats[f"median_{name}"] = round(med, 2)
            stats[f"spread_{name}"] = round(float(np.subtract(*np.percentile(v, [75, 25]))) / med, 3)
    return stats


def _scale_cell(rec: dict) -> str:
    """The per-page scale story: module measured, factor applied, module achieved."""
    if "scale" not in rec:
        return ""
    if rec.get("module") is None:
        return '<br><span class=s title="left at its original scale">module ?</span>'
    out = f' → {rec["module_out"]:.0f}' if rec.get("module_out") else ""
    return (f'<br><span class=s>module {rec["module"]:.0f}{out}px '
            f'×{rec["scale"]:.2f}</span>')


def _flat_cell(rec: dict) -> str:
    """How bent the page's lines were and are (in line heights), if it was flattened."""
    if "bend_before" not in rec:
        return ""
    return f'<br><span class=s>bend {rec["bend_before"]:.1f} → {rec["bend_after"]:.1f}</span>'


def _binarizer_cell(rec: dict) -> str:
    """Which bitmap a DocRes run kept for this page, and why."""
    if "binarizer" not in rec:
        return ""
    cls = "s" if rec["binarizer"] == "docres" else "d"
    return (f'<br><span class={cls}>{rec["binarizer"]} · ink {rec["ink_docres"]:.1%} '
            f'vs Sauvola {rec["ink_sauvola"]:.1%}</span>')


def _write_qc(records, out: Path, method: str, window: int, k: float,
              max_side: int | None, preview: bool, total: int | None = None,
              scale_target: float | None = None, scale_stats: dict | None = None,
              stretch: bool = True):
    rows = []
    for r in records:
        ow, oh = r["orig_size"]
        fw, fh = r["final_size"]
        capped = " capped" if (ow, oh) != (fw, fh) else ""
        dims = f'{ow}×{oh} → {fw}×{fh}{capped}' if capped else f'{ow}×{oh}'
        rows.append(
            f'<tr><td class="n">{r["src"].name}<br><span class=d>{dims}</span>{_scale_cell(r)}'
            f'{_flat_cell(r)}{_binarizer_cell(r)}</td>'
            f'<td><img src="data:image/jpeg;base64,{_thumb_b64(r["orig"])}"></td>'
            f'<td><img src="data:image/jpeg;base64,{_thumb_b64(r["binary"])}"></td>'
            f'<td><img class=detail src="data:image/png;base64,{_detail_b64(_ink_detail_crop(r["binary"]))}"></td></tr>')
    tag = "PREVIEW (nothing written)" if preview else "full run"
    cap = f"max_side={max_side}px" if max_side else "max_side=off (native resolution)"
    cap += " · stretch p2→20/p98→255" if stretch else " · stretch off"
    if method == "docres":
        kept = sum(1 for r in records if r.get("binarizer") == "sauvola")
        cap += f" · Sauvola kept on {kept} of {len(records)} shown (DocRes lost the ink)"
    shown = (f"{len(records)} of {total} images (evenly-spaced sample)"
             if total and total > len(records) else f"{len(records)} images")
    if scale_target:
        s = scale_stats or {}
        pages, rescaled = s.get("pages", 0), s.get("rescaled", 0)
        # every page lands in exactly one of these three buckets, so they add up
        fate = [f"{rescaled}/{pages} resampled"]
        if (on_target := s.get("measured", 0) - rescaled) > 0:
            fate.append(f"{on_target} already on target")
        if s.get("unmeasurable"):
            fate.append(f"{s['unmeasurable']} unmeasurable, left as-is")
        collapse = (f" · module {s.get('median_before', '?')}→{s.get('median_after', '?')}px, "
                    f"spread {s.get('spread_before', '?')}→{s.get('spread_after', '?')} "
                    f"(IQR/median) · {' · '.join(fate)}")
        cap += f" · scale-normalized to {scale_target:.1f}px{collapse}"
    html = f"""<!doctype html><html><head><meta charset=utf-8><title>binarize QC</title><style>
 body{{font-family:system-ui;margin:20px;background:#111;color:#eee}}
 .meta{{color:#9ab;font-family:ui-monospace,monospace;margin-bottom:12px}}
 table{{border-collapse:collapse}} th{{color:#8bd;font-size:13px;padding:6px}}
 td{{padding:4px;text-align:center;vertical-align:top}} td.n{{font-size:10px;color:#9ab;max-width:120px;word-break:break-all}}
 td.n span.d{{color:#c96;font-family:ui-monospace,monospace}}
 td.n span.s{{color:#6c9;font-family:ui-monospace,monospace}}
 td img{{width:240px;height:240px;object-fit:contain;background:#222;border-radius:4px}}
 td img.detail{{width:auto;height:auto;max-width:480px;max-height:480px;image-rendering:pixelated}}</style></head><body>
<h1>Binarization QC — {method}</h1>
<div class=meta>{tag} · window={window}px · k={k} · {cap} · {shown} · judge stroke crispness in the 1:1 detail column, then tune max_side / window / k</div>
<table><tr><th>file</th><th>original</th><th>binarized (black-on-white)</th><th>detail (1:1, ink-centred)</th></tr>{"".join(rows)}</table>
</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
