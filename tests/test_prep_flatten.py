"""Flattening a page along its text lines."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from PIL import Image

from mole.prep import lines as L
from mole.prep import scale as S
from mole.prep.binarize import binarize_folder
from mole.prep.flatten import flatten_page, trusted

from test_prep_lines import WIDTH, _prep, curved, raw  # noqa: F401  (raw is a fixture)

pytest.importorskip("cv2")


def ink(img):
    return np.asarray(img) < 128


def test_curved_lines_come_out_level():
    img, traces = curved(bend=30.0)
    flat = flatten_page(img, ink(img), traces)
    assert flat.bend_before > 1.5 and flat.bend_after < 0.15
    level, _ = curved(bend=0.0)                     # as sharp as lines written level
    assert ink(flat.image).mean(axis=1).max() > 0.9 * ink(level).mean(axis=1).max()


def test_text_is_neither_lost_nor_repeated():
    img, traces = curved(bend=30.0)
    flat = flatten_page(img, ink(img), traces)
    assert flat.image.size[0] == WIDTH
    before, after = ink(img).sum(axis=0), ink(flat.image).sum(axis=0)
    assert np.corrcoef(before, after)[0, 1] > 0.98   # nothing moved sideways
    assert after.sum() == pytest.approx(before.sum(), rel=0.03)


def test_a_flat_page_stays_as_it_is():
    img, traces = curved(bend=0.0)
    flat = flatten_page(img, ink(img), traces)
    assert flat.valid.mean() > 0.98 and abs(flat.image.height - img.height) <= 6


def test_wedges_are_marked_and_masks_ride_along():
    img, traces = curved(bend=30.0)
    flat = flatten_page(img, ink(img), traces)
    assert flat.valid.shape == flat.image.size[::-1] and not flat.valid.all()
    assert (flat.warp_mask(np.ones(ink(img).shape, bool)) == flat.valid).mean() > 0.99
    assert trusted(flat.valid).sum() < flat.valid.sum()
    assert trusted(flat.valid, (600, 300)).shape == (300, 600)


def test_without_lines_there_is_nothing_to_flatten():
    img, traces = curved()
    assert flatten_page(img, ink(img), []) is None
    assert flatten_page(img, ink(img), [L.LineTrace(t.x[:20], t.y[:20], t.height)
                                        for t in traces]) is None


@pytest.mark.parametrize("dark_edge", [False, True])
def test_prep_flattens_and_rescales_by_default(raw, dark_edge):  # noqa: F811
    if dark_edge:                                   # a dark table below the parchment
        a = np.asarray(Image.open(raw / "raw/p.png")).copy()
        a[-25:] = 30
        Image.fromarray(a).save(raw / "raw/p.png")
    r = _prep(raw)
    assert r.exit_code == 0, r.output
    row = next(csv.DictReader((raw / "bin/flatten.csv").open()))
    assert row["flattened"] == "1" and float(row["bend_after"]) < 0.2 < float(row["bend_before"])
    m = S.load_scale(raw / "bin" / S.SCALE_FILENAME).images["p.png"]
    assert m.module_out == pytest.approx(S.DEFAULT_LINE_BODY, rel=0.1)
    out = Image.open(raw / "bin/p.png")
    assert out.size == tuple(m.size) and set(np.unique(np.asarray(out))) <= {0, 255}


def test_prep_can_leave_the_lines_curved(raw):  # noqa: F811
    assert _prep(raw, "--no-flatten").exit_code == 0
    assert not (raw / "bin/flatten.csv").exists()


def test_the_text_zone_rides_along(raw):  # noqa: F811
    from mole.data.zones import ZONES_FILENAME, ZoneEntry, ZoneManifest, save_zones

    w, h = Image.open(raw / "raw/p.png").size
    save_zones(raw / "raw" / ZONES_FILENAME,
               ZoneManifest({}, {"p.png": ZoneEntry((10, 40, w - 10, h - 40), (w, h))}))
    r = _prep(raw)
    assert r.exit_code == 0, r.output
    m = S.load_scale(raw / "bin" / S.SCALE_FILENAME).images["p.png"]
    assert m.module_out == pytest.approx(S.DEFAULT_LINE_BODY, rel=0.12)


def test_folder_function_leaves_pages_curved_unless_asked(raw):  # noqa: F811
    binarize_folder(raw / "raw", raw / "bin")
    assert not (raw / "bin/flatten.csv").exists()
    assert Image.open(raw / "bin/p.png").size == Image.open(raw / "raw/p.png").size
