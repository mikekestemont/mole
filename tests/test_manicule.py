"""Manicule as the default text-zone detector. No test loads the weights."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mole.prep import detect as D
from mole.prep.run import prep_folder, qc_from_zones


class _T(np.ndarray):
    """Array with the two torch methods the detector calls."""

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _t(a):
    return np.asarray(a, dtype=float).view(_T)


def _detector(result):
    det = D.ManiculeTextZoneDetector.__new__(D.ManiculeTextZoneDetector)
    det.model = SimpleNamespace(predict=lambda *a, **k: [result])
    det.model_id, det.conf, det.device = "manicule:test", 0.25, None
    return det


def _two_columns():
    """A 400x200 page seen as a 100x100 mask: gain 1/4, 25 px of letterbox on top.

    Each column's region mask lacks the pixels of its lines, as Manicule's does.
    """
    masks, xyxy, cls = [], [], []
    for x0, x1 in ((5, 45), (55, 95)):
        region = np.zeros((100, 100))
        region[30:70, x0:x1] = 1
        for y in (32, 44, 56):
            line = np.zeros((100, 100))
            line[y:y + 6, x0:x1] = 1
            region[y:y + 6, x0:x1] = 0
            masks.append(line), cls.append(1)
            xyxy.append([x0 * 4, (y - 25) * 4, x1 * 4, (y + 6 - 25) * 4])
        masks.append(region), cls.append(0)
        xyxy.append([x0 * 4, 20, x1 * 4, 180])
    b = np.array(xyxy, float)
    xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                     b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
    return SimpleNamespace(names={0: "TextRegion", 1: "TextLine"},
                           masks=SimpleNamespace(data=_t(masks)),
                           boxes=SimpleNamespace(cls=_t(cls), conf=_t([0.9] * len(cls)),
                                                 xyxy=_t(b), xywh=_t(xywh)))


@pytest.fixture
def page(tmp_path):
    Image.new("RGB", (400, 200), "white").save(tmp_path / "p.png")
    return tmp_path


def test_columns_stay_separate_and_map_back_to_page_pixels(page):
    pytest.importorskip("cv2")
    dets = _detector(_two_columns()).detect(page / "p.png")
    assert [d.label for d in dets] == ["TextRegion"] * 2
    for d, want in zip(dets, ((20, 20, 180, 180), (220, 20, 380, 180))):
        assert np.abs(np.array(d.bbox) - want).max() <= 4   # one mask pixel
    assert D.main_text_zone(dets) == D.union_bbox(dets)


def test_nothing_found_falls_back_to_the_page(page):
    det = _detector(SimpleNamespace(masks=None))
    manifest, records = prep_folder(page, detector=det)
    assert records[0].fell_back and manifest.images["p.png"].bbox is None


def test_outlines_survive_the_manifest(page):
    pytest.importorskip("cv2")
    prep_folder(page, detector=_detector(_two_columns()))
    stored = json.loads((page / "zones.json").read_text())["images"]["p.png"]["detections"]
    assert len(stored) == 2 and len(stored[0]) == 7
    rec = qc_from_zones(page, qc_html=page / "qc.html")[0]
    assert rec.detections[0].polygon == [tuple(p) for p in stored[0][6]]


def test_manicule_is_the_default_and_missing_weights_are_explained(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv(D.MANICULE_ENV, raising=False)
    with pytest.raises(FileNotFoundError, match="--manicule-weights"):
        D.manicule_weights_path(download=False)
    with pytest.raises(FileNotFoundError):
        D.get_detector(weights=tmp_path / "absent.pt")
    cached = tmp_path / "mole" / "manicule" / D.MANICULE_FILE
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"not the model")
    with pytest.raises(RuntimeError, match="SHA-256"):
        D.manicule_weights_path()
    w = tmp_path / "w.pt"
    w.touch()
    monkeypatch.setenv(D.MANICULE_ENV, str(w))
    assert D.manicule_weights_path() == w
