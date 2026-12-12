"""DocRes binarization: prompt parity, tiling, weights checks and the Sauvola fallback.

No test downloads the weights: the network is exercised with a small random model.
"""

from __future__ import annotations

import csv

import numpy as np
import pytest
from PIL import Image

from mole.prep import binarize as B
from mole.prep import docres as D


def _parchment(h=150, w=210, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(200, 12, (h, w)).clip(0, 255).astype(np.uint8)
    a[40:55, 20:190] = 50
    a[90:104, 30:170] = 60
    return a


def test_prompt_matches_the_official_opencv_skimage_code():
    cv2 = pytest.importorskip("cv2")
    skf = pytest.importorskip("skimage.filters")
    g = _parchment()
    # the official SauvolaModBinarization + binarization_promptv2, on grey as BGR
    bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    short = min(g.shape)
    n1 = int(0.05 * short) + (int(0.05 * short) % 2 == 0)
    n2 = int(0.1 * short) + (int(0.1 * short) % 2 == 0)
    t1 = skf.threshold_sauvola(g, window_size=n1, k=0.5)
    c = t1.astype(np.float32).copy()
    c[g > t1] = (g[g > t1] - t1[g > t1]) / (g.max() - t1[g > t1])
    c[g <= t1] = 0
    new_in = (c * 255.0).astype(np.uint8)
    t2 = skf.threshold_sauvola(new_in, window_size=n2, k=0.5)
    res = g.copy()
    res[new_in <= t2] = 0
    res[new_in > t2] = 255
    x = cv2.Sobel(bgr, cv2.CV_16S, 1, 0)
    y = cv2.Sobel(bgr, cv2.CV_16S, 0, 1)
    hf = cv2.cvtColor(cv2.addWeighted(cv2.convertScaleAbs(x), 0.5,
                                      cv2.convertScaleAbs(y), 0.5, 0), cv2.COLOR_BGR2GRAY)
    ref = np.stack([t2.astype(np.uint8), hf, res], -1)
    assert np.array_equal(D.prompt(g), ref)


def _tiny_model():
    import torch

    torch.manual_seed(0)
    arch = dict(D.ARCH, dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1)
    return D._build_restormer(**arch).eval(), torch.device("cpu")


def test_official_parameter_names_are_kept():
    model = D._build_restormer(**D.ARCH)
    keys = set(model.state_dict())
    for k in ("patch_embed.proj.weight", "encoder_level1.0.norm1.body.weight",
              "encoder_level1.0.attn.temperature", "latent.3.ffn.dwconv.weight",
              "reduce_chan_level3.weight", "refinement.3.attn.qkv.weight",
              "skip_conv.weight", "output.weight"):
        assert k in keys
    assert sum(p.numel() for p in model.parameters()) > 15_000_000


@pytest.mark.parametrize("shape", [(37, 51), (150, 210), (203, 97)])
def test_tiled_output_has_the_page_shape_and_is_bitonal(shape):
    model, dev = _tiny_model()
    g = _parchment(*shape)
    out = D.binarize_gray(model, dev, g, tile=64, overlap=16)
    assert out.shape == g.shape and out.dtype == np.uint8
    assert set(np.unique(out).tolist()) <= {0, 255}


def test_a_page_inside_one_tile_ignores_the_overlap():
    model, dev = _tiny_model()
    g = _parchment(40, 56)
    a = D.binarize_gray(model, dev, g, tile=64, overlap=16)
    b = D.binarize_gray(model, dev, g, tile=64, overlap=8)
    assert np.array_equal(a, b)


def test_bad_tile_is_refused():
    model, dev = _tiny_model()
    with pytest.raises(ValueError):
        D.binarize_gray(model, dev, _parchment(), tile=60, overlap=16)


def test_weights_with_the_wrong_hash_are_refused(tmp_path):
    bad = tmp_path / "docres.pkl"
    bad.write_bytes(b"not the weights")
    with pytest.raises(RuntimeError, match="SHA-256"):
        D.weights_path(bad)
    with pytest.raises(FileNotFoundError):
        D.weights_path(tmp_path / "missing.pkl")


class _Stub:
    """Stands in for DocResBinarizer: 'keep' returns Sauvola-like ink, 'lose' blank paper."""

    mode = "keep"

    def __init__(self, weights=None, device=None, **kw):
        self.device = "cpu"

    def __call__(self, gray):
        if _Stub.mode == "lose":
            return np.full(gray.shape, 255, np.uint8)
        return np.where(gray < 128, 0, 255).astype(np.uint8)


def _folder(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    Image.fromarray(_parchment()).save(src / "a.png")
    return src


@pytest.mark.parametrize("mode,kept", [("keep", "docres"), ("lose", "sauvola")])
def test_docres_falls_back_to_sauvola_when_the_ink_is_lost(tmp_path, monkeypatch, mode, kept):
    monkeypatch.setattr(D, "DocResBinarizer", _Stub)
    _Stub.mode = mode
    src, out = _folder(tmp_path), tmp_path / "out"
    recs = B.binarize_folder(src, out, method="docres", qc_html=tmp_path / "qc.html")
    assert recs[0]["binarizer"] == kept
    rows = list(csv.DictReader((out / B.BINARIZE_LOG).open(encoding="utf-8")))
    assert rows[0]["filename"] == "a.png" and rows[0]["binarizer"] == kept
    written = np.asarray(Image.open(out / "a.png"))
    sauvola = np.asarray(B.binarize_image(Image.open(src / "a.png")))
    assert np.array_equal(written, sauvola) == (kept == "sauvola")
    assert kept in (tmp_path / "qc.html").read_text(encoding="utf-8")


def test_min_ink_zero_never_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DocResBinarizer", _Stub)
    _Stub.mode = "lose"
    recs = B.binarize_folder(_folder(tmp_path), tmp_path / "out", method="docres",
                             docres_min_ink=0.0)
    assert recs[0]["binarizer"] == "docres"


def test_sauvola_run_writes_no_binarizer_log(tmp_path):
    out = tmp_path / "out"
    B.binarize_folder(_folder(tmp_path), out)
    assert not (out / B.BINARIZE_LOG).exists()


def test_unknown_method_is_refused(tmp_path):
    with pytest.raises(ValueError):
        B.binarize_folder(_folder(tmp_path), tmp_path / "out", method="otsu")
