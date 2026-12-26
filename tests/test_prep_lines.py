"""The ``straight`` script module: lines found by Manicule, straightened, measured.

No test loads the weights: the line finder is replaced by one that knows the lines.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from mole.prep import lines as L
from mole.prep import scale as S
from mole.prep.binarize import binarize_folder

WIDTH, PITCH, N_LINES = 1200, 48, 8


def curved(body: int = 14, bend: float = 30.0, seed: int = 0) -> tuple[Image.Image, list]:
    """A page of lines that rise and fall by ``bend`` px, and the traces of those lines."""
    rng = np.random.default_rng(seed)
    x = np.arange(20, WIDTH - 20)
    wave = bend * np.sin(2 * np.pi * x / WIDTH)
    a = np.full((PITCH * (N_LINES + 3), WIDTH), 255, np.uint8)
    traces = []
    for k in range(N_LINES):
        top = np.round(PITCH * (k + 1.7) + wave).astype(int)
        for i, col in enumerate(x):
            if (col // 9) % 4 != 3 and rng.random() < 0.55:
                a[top[i]:top[i] + body, col] = 0
            if col % 37 < 3:
                a[top[i] - body // 2:top[i], col] = 0       # ascender
        traces.append(L.LineTrace(x, top + body / 2, 2.0 * body))
    return Image.fromarray(a), traces


def measure(img, traces, **kw):
    return S.estimate_module(img, lines=traces, **kw)


def test_straight_is_the_default():
    assert S.DEFAULT_METHOD == "straight"
    assert S.PageScaler(12.0).method == "straight"


def test_curved_lines_measure_like_flat_ones():
    flat, bent = measure(*curved(bend=0)), measure(*curved(bend=30))
    assert flat.method == "straight" and 12 <= flat.module <= 16
    assert bent.module == pytest.approx(flat.module, rel=0.05)
    old = [S.estimate_module(curved(bend=b)[0], method="profile").module for b in (0, 30)]
    assert old[1] is None or abs(old[1] / old[0] - 1) > 0.1      # what it replaces


def test_measure_follows_a_resample_without_finding_the_lines_again():
    img, traces = curved()
    base = measure(img, traces).module
    for f in (0.6, 1.7):
        got = measure(S.resample(img, f, rethreshold=True), [t.scaled(f) for t in traces])
        assert got.module == pytest.approx(base * f, rel=0.1)


def test_a_rough_trace_is_corrected_by_the_ink():
    img, traces = curved()
    off = [L.LineTrace(t.x, t.y + 4 * np.sin(t.x / 60), t.height) for t in traces]
    assert measure(img, off).module == pytest.approx(measure(img, traces).module, rel=0.08)


def test_jump_to_the_next_line_is_cut():
    x = np.arange(1000)
    fine = L.LineTrace(x, 100 + 0.08 * x, 28.0)
    assert L.split_jumps(fine) == [fine]                    # a slanting line is no jump
    step = 48 / (1 + np.exp(-(x - 700) / 12))
    parts = L.split_jumps(L.LineTrace(x, 100 + 0.08 * x + step, 28.0))
    assert len(parts) == 2
    assert parts[0].x[-1] < 700 < parts[1].x[0]
    assert np.ptp(parts[0].y - 0.08 * parts[0].x) < 0.3 * 28


def test_mask_is_traced_in_page_pixels():
    mask = np.zeros((100, 100), bool)
    mask[40:46, 10:90] = True
    t = L.trace_mask(mask, gain=0.25, left=0, top=25, width=400)
    assert t.x[0] == pytest.approx(42, abs=2) and t.x[-1] == pytest.approx(358, abs=2)
    assert t.height == 24 and np.allclose(t.y, (43 - 25) * 4)
    assert L.trace_mask(np.zeros((9, 9), bool), 1, 0, 0, 9) is None


def test_too_little_text_is_left_alone():
    img, traces = curved()
    assert measure(img, []).module is None
    assert S.estimate_module(Image.new("L", (400, 300), 255)).module is None  # no detector run


def test_lines_are_found_on_the_zone_of_the_unbinarized_page(monkeypatch):
    img, traces = curved()
    seen = []
    monkeypatch.setattr(L, "find_lines", lambda page: seen.append(page) or traces)
    grey = Image.fromarray((np.asarray(img) * 0.6 + 40).astype(np.uint8)).convert("RGB")
    S.estimate_module(img, (0, 0, 900, 400), source=grey)
    assert seen[0].size == (900, 400) and seen[0].mode == "RGB"
    S.estimate_module(Image.fromarray(255 - np.asarray(img)))    # white ink on black
    assert np.asarray(seen[1]).mean() > 128                      # shown as black on white


def test_prep_finds_the_lines_once_per_page(tmp_path, monkeypatch):
    img, traces = curved()
    (tmp_path / "raw").mkdir()
    Image.fromarray((np.asarray(img) * 0.7 + 40).astype(np.uint8)).save(tmp_path / "raw/p.png")
    calls = []
    monkeypatch.setattr(L, "find_lines", lambda page: calls.append(1) or traces)
    binarize_folder(tmp_path / "raw", tmp_path / "bin", normalize_scale="straight",
                    target_module=10.0)
    m = S.load_scale(tmp_path / "bin" / S.SCALE_FILENAME)
    assert len(calls) == 1 and m.meta["method"] == "straight"
    assert m.images["p.png"].module_out == pytest.approx(10.0, rel=0.1)


# ------------------------------------------------------- a target keeps its own unit
def test_codebook_target_brings_its_method(tmp_path):
    from mole.embed.extract import _resolve_scaler

    def method(prov, **kw):
        (tmp_path / "cb.npy.json").write_text(json.dumps(prov))
        args = {"scale_normalize": None, "target_module": None, **kw}
        return _resolve_scaler([tmp_path], codebook_from=tmp_path / "cb.npy", **args)[0].method

    assert method({"script_module_target": 24.0}) == "profile"            # older codebooks
    assert method({"script_module_target": 12.7, "scale_method": "lines"}) == "lines"
    assert method({"script_module_target": 24.0}, scale_method="lines") == "lines"
    assert method({"script_module_target": 24.0}, target_module=12.0) == "straight"


def test_measurements_in_another_unit_are_not_reused(tmp_path):
    old = S.ScaleManifest(meta=S.scale_meta(24.0, "profile", "given"))
    assert S.PageScaler(12.0, manifest=old).manifest is None
    assert S.PageScaler(24.0, manifest=old, method="profile").manifest is old


# ------------------------------------------------------------- the default in `mole prep`
@pytest.fixture
def raw(tmp_path, monkeypatch):
    img, traces = curved()
    (tmp_path / "raw").mkdir()
    Image.fromarray((np.asarray(img) * 0.7 + 40).astype(np.uint8)).save(tmp_path / "raw/p.png")
    monkeypatch.setattr(L, "find_lines", lambda page: traces)
    return tmp_path


def _prep(root, *args):
    from typer.testing import CliRunner

    from mole.cli.main import app

    return CliRunner().invoke(app, ["prep", str(root / "raw"), "--binarize", "sauvola",
                                    "--binarize-out", str(root / "bin"),
                                    "--qc", str(root / "qc.html"), *args])


def test_prep_rescales_by_default(raw):
    assert _prep(raw).exit_code == 0
    m = S.load_scale(raw / "bin" / S.SCALE_FILENAME)
    assert m.meta["method"] == "straight" and m.target == S.DEFAULT_LINE_BODY
    assert m.images["p.png"].module_out == pytest.approx(S.DEFAULT_LINE_BODY, rel=0.1)


def test_prep_can_keep_the_original_scale(raw):
    assert _prep(raw, "--normalize-scale", "none", "--no-flatten").exit_code == 0
    assert S.find_scale(raw / "bin") is None
    assert Image.open(raw / "bin/p.png").size == Image.open(raw / "raw/p.png").size


def test_prep_zero_target_is_the_corpus_median(raw):
    assert _prep(raw, "--target-module", "0").exit_code == 0
    assert S.load_scale(raw / "bin" / S.SCALE_FILENAME).meta["target_source"].startswith("auto")


def test_prep_says_what_is_missing_without_the_detector(raw, monkeypatch):
    def missing(page):
        raise ImportError("pip install 'mole[detect]'")

    monkeypatch.setattr(L, "find_lines", missing)
    r = _prep(raw)
    assert r.exit_code == 1 and "mole[detect]" in r.output
