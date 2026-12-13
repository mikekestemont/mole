import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mole.xvlad.data import ink_page, ink_patches, labelled_pages, seed_for  # noqa: E402
from mole.xvlad.model import (XVLAD, XVLADNet, batch_hard_soft_triplet,  # noqa: E402
                              load_xvlad, save_xvlad)
from mole.xvlad.train import (TrainConfig, embed_items, retrieval_map,  # noqa: E402
                              split_writers, train_xvlad)


@pytest.mark.parametrize("intra", ["global", "head"])
def test_chunked_sums_equal_one_pass_and_order_is_irrelevant(intra):
    torch.manual_seed(0)
    head = XVLAD(in_dim=16, heads=4, head_dim=8, intra_norm=intra).eval()
    x = torch.randn(1, 50, 16)
    whole = head(x)
    chunked = head.finalize(head.partial(x[:, :13]) + head.partial(x[:, 13:]))
    assert torch.allclose(whole, chunked, atol=1e-6)
    assert torch.allclose(whole, head(x[:, torch.randperm(50)]), atol=1e-6)
    assert whole.shape == (1, 32)
    assert torch.allclose(whole.norm(dim=-1), torch.ones(1))


def test_keep_scores_are_a_softmax_share():
    head = XVLAD(in_dim=16, heads=2, head_dim=8, ghosts=2)
    _, keep = head.local(torch.randn(3, 5, 16))
    assert keep.shape == (3, 5, 2) and ((keep > 0) & (keep < 1)).all()


def test_triplet_prefers_separated_writers():
    y = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1., 0], [1, 0], [0, 1], [0, 1]])
    bad = good[[0, 2, 1, 3]]
    assert batch_hard_soft_triplet(good, y) < batch_hard_soft_triplet(bad, y)


def test_resnet_keeps_stride_8():
    net = XVLADNet("resnet18").eval()
    with torch.no_grad():
        maps = net.encoder.layer4(net.encoder.layer3(net.encoder.layer2(net.encoder.layer1(
            net.encoder.conv1(torch.zeros(1, 3, 32, 32))))))
        out = net(torch.zeros(2, 3, 3, 32, 32))
    assert maps.shape[-1] == 4 and out.shape == (2, 256)


def test_patches_are_centred_on_ink():
    page = np.full((100, 100), 255, np.uint8)
    page[40, 70] = 0
    p = ink_patches(page, 3, np.random.default_rng(0))
    assert p.shape == (3, 32, 32) and (p[:, 16, 16] == 0).all()
    assert (p == 0).sum() == 3


def test_ink_page_is_dark_on_light_for_either_polarity(tmp_path):
    from PIL import Image

    a = np.zeros((64, 64), np.uint8)
    a[10:14] = 255                                       # white ink on black
    Image.fromarray(a).save(tmp_path / "p.png")
    out = ink_page(tmp_path / "p.png", module=None)
    assert out[12, 5] == 0 and out[40, 5] == 255


def test_labels_match_on_stem(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "b.png").write_bytes(b"x")
    (tmp_path / "labels.csv").write_text("filename,hand_id\na.JPG,h1\nb.jpg,\n")
    pages = labelled_pages(tmp_path, name="set")
    assert [(p.path.name, p.writer) for p in pages] == [("a.png", "set/h1")]


def test_seed_depends_on_name_only():
    assert seed_for("a").integers(1 << 30) == seed_for("a").integers(1 << 30)
    assert seed_for("a").integers(1 << 30) != seed_for("b").integers(1 << 30)


def test_split_is_writer_disjoint():
    from mole.xvlad.data import Page

    pages = [Page(f"{w}-{i}", f"w{w}") for w in range(20) for i in range(3)]
    pages.append(Page("solo", "solo"))
    train, val, held = split_writers(pages, 0.2, 2, 0)
    assert len(held) == 4
    assert not {pages[i].writer for i in train} & {pages[i].writer for i in val}
    assert "solo" not in {pages[i].writer for i in train + val}


def test_retrieval_map_perfect_and_chance():
    v = np.eye(2)[[0, 0, 1, 1]].astype(np.float32)
    assert retrieval_map(v, ["a", "a", "b", "b"]) == (1.0, 1.0)
    assert retrieval_map(v, ["a", "b", "a", "b"])[0] < 0.6


def test_training_on_tokens_learns_and_round_trips(tmp_path):
    from mole.xvlad.data import Page

    rng = np.random.default_rng(0)
    pages, pool = [], []
    for w in range(12):
        centre = rng.normal(size=16)
        for i in range(3):
            pages.append(Page(f"{w}-{i}", f"w{w}"))
            pool.append((centre + 0.5 * rng.normal(size=(40, 16))).astype(np.float16))
    torch.manual_seed(0)
    model = XVLADNet("tokens", token_dim=16, feat_dim=32, head_dim=8, dropout=0.0)
    cfg = TrainConfig(steps=60, set_size=16, lr=3e-3, warmup=5, val_every=30,
                      val_writers=0.25, val_items=40)
    report = train_xvlad(model, pool, pages, cfg, torch.device("cpu"), log=lambda *_: None)
    assert report["best_val_map"] > 0.9
    path = save_xvlad(tmp_path / "m.pt", model, {})
    again, _ = load_xvlad(path)
    a = embed_items(model, pool[0], "cpu", chunk=7)
    assert torch.allclose(a, embed_items(again, pool[0], "cpu"), atol=1e-5)
