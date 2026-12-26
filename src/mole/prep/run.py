"""`mole prep` runner: detect the main text zone, store coordinates, QC.

Primary output is a ``zones.json`` manifest (stored coordinates for reuse) written
into the dataset folder — auto-discovered downstream like ``labels.csv``. The
detector runs ONCE; training/augview/embedding read the manifest and sample
windows inside the zone. Materialising cropped images is opt-in (``write_crops``).

Pipeline per page: detect regions -> main text zone (union of text-family boxes,
padded) -> record bbox + detections. Pages with no text zone are recorded with a
null bbox (``fell_back``) and downstream samples the whole page.
"""

from __future__ import annotations

import datetime as _dt
import random
from dataclasses import dataclass
from pathlib import Path

from mole.data.datasets import IMAGE_EXTENSIONS
from mole.data.zones import ZONES_FILENAME, ZoneEntry, ZoneManifest, save_zones
from mole.prep.detect import (DEFAULT_METHOD, Detection, TextZoneDetector, get_detector,
                              main_text_zone, ZONE_FAMILIES)
from mole.progress import track


@dataclass
class PrepRecord:
    """Per-page prep result, consumed by the QC sheet."""

    path: Path
    size: tuple[int, int]
    detections: list[Detection]
    zone: tuple[int, int, int, int] | None
    fell_back: bool
    crop_path: Path | None = None


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def prep_folder(input_dir: str | Path, zones_out: str | Path | None = None,
                method: str = DEFAULT_METHOD, padding: int = 16, padding_frac: float = 0.0,
                conf: float = 0.25,
                sample: int | None = None, zone_families: tuple[str, ...] = ZONE_FAMILIES,
                qc_html: str | Path | None = None, write_crops: str | Path | None = None,
                seed: int = 0, detector: TextZoneDetector | None = None,
                **detector_kwargs) -> tuple[ZoneManifest, list[PrepRecord]]:
    """Detect the main text zone for every page and store coordinates.

    Parameters
    ----------
    zones_out:
        Where to write ``zones.json``. Defaults to ``<input_dir>/zones.json`` so it
        is auto-discovered by augview/training.
    padding / padding_frac:
        Margin around the detected zone, in px and as a share of the page's short
        side respectively; the larger of the two wins per page.
    write_crops:
        If given, also materialise cropped images into this folder (opt-in).
    method:
        ``"manicule"`` (default), ``"yolo"`` or ``"heuristic"``. Ignored if ``detector`` is given.

    Returns ``(manifest, records)``; ``records`` drive the QC sheet.
    """
    from mole.data.patches import load_rgb

    input_dir = Path(input_dir)
    files = _list_images(input_dir)
    if not files:
        raise FileNotFoundError(f"No images found in {input_dir!r}")
    if sample is not None and sample < len(files):
        random.seed(seed)
        files = sorted(random.sample(files, sample))

    det = detector or get_detector(method, conf=conf, **detector_kwargs)
    crops_dir = Path(write_crops) if write_crops else None
    if crops_dir:
        crops_dir.mkdir(parents=True, exist_ok=True)

    records: list[PrepRecord] = []
    entries: dict[str, ZoneEntry] = {}
    for f in track(files, "Detecting text zones", unit="page"):
        img = load_rgb(f)
        dets = det.detect(f)
        zone = main_text_zone(dets, zone_families, img.size, padding=padding,
                              padding_frac=padding_frac)
        fell_back = zone is None

        crop_path = None
        if crops_dir:
            box = zone if zone is not None else (0, 0, img.size[0], img.size[1])
            crop_path = crops_dir / f.name
            img.crop(box).save(crop_path)

        records.append(PrepRecord(path=f, size=img.size, detections=dets,
                                  zone=zone, fell_back=fell_back, crop_path=crop_path))
        entries[f.name] = ZoneEntry(
            bbox=zone, size=img.size, fell_back=fell_back,
            detections=[[d.label, round(d.score, 3), *map(int, d.bbox)]
                        + ([[[int(x), int(y)] for x, y in d.polygon]] if d.polygon else [])
                        for d in dets],
        )

    manifest = ZoneManifest(
        meta={
            "detector": det.name,
            "model": getattr(det, "model_id", det.name),
            "padding": padding,
            "padding_frac": padding_frac,
            "zone_families": list(zone_families),
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
        },
        images=entries,
    )
    zones_path = Path(zones_out) if zones_out else input_dir / ZONES_FILENAME
    save_zones(zones_path, manifest)

    from mole.prep.qc import build_contact_sheet
    if qc_html:
        build_contact_sheet(records, qc_html, detector_name=det.name)
    return manifest, records


def qc_from_zones(input_dir: str | Path, zones_out: str | Path | None = None,
                  qc_html: str | Path = "outputs/prep_qc.html",
                  write_crops: str | Path | None = None) -> list[PrepRecord]:
    """Rebuild the QC sheet (and optionally crops) from an existing ``zones.json``.

    Fast: reuses stored coordinates + detections, so it runs the detector NOT at
    all — no GPU, no ``mole[detect]`` needed. Use this to re-view prep results, or
    after hand-editing the manifest. Outlines are restored when the manifest has them.
    """
    from mole.data.patches import load_rgb
    from mole.data.zones import find_zones, load_zones
    from mole.prep.qc import build_contact_sheet

    input_dir = Path(input_dir)
    zones_path = Path(zones_out) if zones_out else (find_zones(input_dir) or input_dir / ZONES_FILENAME)
    if not Path(zones_path).is_file():
        raise FileNotFoundError(f"No zones.json at {zones_path}. Run `mole prep {input_dir}` first.")
    manifest = load_zones(zones_path)

    crops_dir = Path(write_crops) if write_crops else None
    if crops_dir:
        crops_dir.mkdir(parents=True, exist_ok=True)

    records: list[PrepRecord] = []
    for name, entry in track(list(manifest.images.items()), "Rebuilding QC", unit="page"):
        img_path = input_dir / name
        if not img_path.is_file():
            continue
        dets = [Detection(bbox=tuple(d[2:6]), label=d[0], score=float(d[1]),
                          polygon=[tuple(p) for p in d[6]] if len(d) > 6 else None)
                for d in entry.detections]
        crop_path = None
        if crops_dir:
            box = tuple(entry.bbox) if entry.bbox else (0, 0, *entry.size)
            crop_path = crops_dir / name
            load_rgb(img_path).crop(box).save(crop_path)
        records.append(PrepRecord(path=img_path, size=tuple(entry.size), detections=dets,
                                  zone=tuple(entry.bbox) if entry.bbox else None,
                                  fell_back=entry.fell_back, crop_path=crop_path))

    build_contact_sheet(records, qc_html, detector_name=manifest.meta.get("detector", ""))
    return records
