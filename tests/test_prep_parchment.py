"""Masking the background of fragments (no model needed: SAM and Manicule are stubbed)."""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from mole.prep import parchment as P

LINE = 20.0
MOUNTS = {"black": (25, 25, 25), "grey": (120, 122, 125), "white": (250, 250, 252)}


def fragment(mount, hole=True):
    """Parchment with 'writing' on a mount: (rgb, true parchment, text outline)."""
    rgb = np.empty((400, 600, 3), np.uint8)
    rgb[:] = mount
    sheet = np.zeros((400, 600), bool)
    sheet[50:350, 80:520] = True
    rgb[sheet] = (205, 185, 150)
    if hole:
        rgb[180:220, 280:330] = mount
        sheet[180:220, 280:330] = False
    for y in range(80, 320, 30):
        for x in range(110, 490, 12):
            if sheet[y:y + 14, x:x + 4].all():
                rgb[y:y + 14, x:x + 4] = (60, 40, 30)
    return rgb, sheet, [(100, 70), (500, 70), (500, 330), (100, 330)]


@pytest.fixture(autouse=True)
def no_lines(monkeypatch):
    monkeypatch.setattr("mole.prep.lines.find_lines", lambda page: [])


@pytest.mark.parametrize("mount", MOUNTS)
def test_hole_is_found_by_the_colour_of_the_mount(mount):
    rgb, sheet, _ = fragment(MOUNTS[mount])
    whole = sheet.copy()
    whole[180:220, 280:330] = True                      # what SAM returns: the hole is missed
    hole = P.find_holes(rgb, whole, LINE)
    assert hole[185:215, 285:325].mean() > 0.95
    assert hole.sum() < 1.6 * 40 * 50                   # and nothing but the hole


def test_letters_in_the_colour_of_the_mount_are_no_holes():
    rgb, sheet, _ = fragment((60, 40, 30), hole=False)
    assert not P.find_holes(rgb, sheet, LINE).any()


def test_no_mount_no_holes():
    rgb, _, _ = fragment(MOUNTS["black"])
    assert not P.find_holes(rgb, np.ones(rgb.shape[:2], bool), LINE).any()


@pytest.mark.parametrize("mount", MOUNTS)
def test_painting_leaves_no_edge_and_no_letter_changes(mount):
    rgb, sheet, _ = fragment(MOUNTS[mount])
    out = np.asarray(P.paint_mount(Image.fromarray(rgb), sheet, LINE, (600, 400))).astype(int)
    assert np.abs(out[~sheet] - (205, 185, 150)).max() < 40
    inner = np.zeros_like(sheet)
    inner[75:325, 105:270] = True
    assert (out[inner] == rgb[inner]).all()


def test_spots_lie_between_the_letters():
    rgb, _, outline = fragment(MOUNTS["black"], hole=False)
    spots = P.blank_spots(rgb, outline)
    assert len(spots) == P.SPOTS
    assert all(rgb[y, x].sum() > 400 for x, y in spots)
    assert P.blank_spots(rgb, [(0, 0), (3, 0), (3, 3)]) == []


def test_bad_answer_from_sam_changes_no_pixel():
    rgb, _, outline = fragment(MOUNTS["black"])
    page = Image.fromarray(rgb)
    out = P.clean_page(page, [outline], lambda *a: np.zeros(rgb.shape[:2], bool))
    assert out.parchment is None and out.image is page
    assert P.clean_page(page, [], None) is None


@pytest.mark.parametrize("flatten", [False, True])
def test_folder_run(tmp_path, monkeypatch, flatten):
    from mole.prep import binarize as B

    rgb, sheet, _ = fragment(MOUNTS["black"])
    src = tmp_path / "in"
    src.mkdir()
    Image.fromarray(rgb).save(src / "a.png")
    Image.fromarray(rgb).save(src / "none.png")
    columns = [[[100, 70], [240, 70], [240, 330], [100, 330]],
               [[360, 70], [500, 70], [500, 330], [360, 330]]]
    entry = lambda dets: {"bbox": None, "size": [600, 400], "detections": dets}
    (src / "zones.json").write_text(json.dumps({"meta": {}, "images": {
        "a.png": entry([["TextRegion", 0.9, 0, 0, 1, 1, c] for c in columns]),
        "none.png": entry([])}}))
    monkeypatch.setattr(P, "ParchmentFinder", lambda: lambda *a: sheet)
    monkeypatch.setattr("mole.prep.detect.ManiculeTextZoneDetector",
                        lambda: type("D", (), {"detect": lambda self, p: []})())
    B.binarize_folder(src, tmp_path / "now", flatten=flatten)
    B.binarize_folder(src, tmp_path / "out", flatten=flatten, mask_background=True)
    ink = np.asarray(Image.open(tmp_path / "out" / "a.png")) < 128
    now = np.asarray(Image.open(tmp_path / "now" / "a.png")) < 128
    assert not ink[:55].any() and not ink[:, :85].any()             # edges and mount are gone
    assert not ink[:, 256:344].any()                                # and so is the gutter
    assert (ink == now)[80:320, 110:230].mean() > 0.99              # the letters are not
    same = np.asarray(Image.open(tmp_path / "out" / "none.png"))
    assert (same == np.asarray(Image.open(tmp_path / "now" / "none.png"))).all()
    rows = list(csv.DictReader((tmp_path / "out" / "mask.csv").open()))
    assert [(r["text_found"], r["mount_painted"]) for r in rows] == [("1", "1"), ("0", "0")]
