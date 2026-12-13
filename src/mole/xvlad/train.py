"""Train an X-VLAD model from writer labels.

Objective (paper, sect. 4.3 and 5.1; weights from the released configs): ArcFace
(margin 0.2, scale 64) plus 10 x a batch-hard soft-margin triplet loss. A batch
holds several writers with several samples each; a sample is a SET of patches
(or tokens) from one page, sometimes split into 2 or 4 smaller sets so the model
learns to cope with little ink.

Model selection uses writers held out from training. Never select on a test set.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

from mole.xvlad.data import Page
from mole.xvlad.model import XVLADNet, arcface_loss, batch_hard_soft_triplet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    steps: int = 3000
    writers_per_batch: int = 4
    samples_per_writer: int = 4
    set_size: int = 64                       # patches (or tokens) per sample
    splits: tuple[int, ...] = (1, 1, 2, 2, 4, 4)
    lr: float = 5e-4
    lr_min: float = 1e-6
    warmup: int = 300
    weight_decay: float = 2e-2
    triplet_weight: float = 10.0
    arc_margin: float = 0.2
    arc_scale: float = 64.0
    augment: bool = True                     # patches only
    val_writers: float = 0.1
    val_every: int = 250
    val_items: int = 512                     # patches (tokens) per page at validation
    min_pages: int = 2
    seed: int = 0


def split_writers(pages: list[Page], fraction: float, min_pages: int, seed: int
                  ) -> tuple[list[int], list[int], list[str]]:
    """Writer-disjoint (train page ids, validation page ids, held-out writers).

    Writers with fewer than ``min_pages`` pages give no positive pair and are
    left out of both.
    """
    by_writer: dict[str, list[int]] = {}
    for i, p in enumerate(pages):
        by_writer.setdefault(p.writer, []).append(i)
    writers = sorted(w for w, ids in by_writer.items() if len(ids) >= min_pages)
    order = np.random.default_rng(seed).permutation(len(writers))
    held = [writers[i] for i in order[:round(len(writers) * fraction)]]
    val = [i for w in held for i in by_writer[w]]
    train = [i for w in writers if w not in set(held) for i in by_writer[w]]
    return train, val, held


def augment_patches(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """``x [B, M, h, w]`` in [0,1]: one crop/aspect/flip draw per set (per page)."""
    b, m, h, w = x.shape

    def uniform(lo, hi):
        return torch.rand(b, generator=gen) * (hi - lo) + lo

    area = uniform(0.8, 1.0)
    ratio = torch.exp(uniform(math.log(3 / 4), math.log(4 / 3)))
    sx, sy = (area * ratio).sqrt().clamp(max=1.0), (area / ratio).sqrt().clamp(max=1.0)
    tx, ty = uniform(-1, 1) * (1 - sx), uniform(-1, 1) * (1 - sy)
    fx = torch.where(torch.rand(b, generator=gen) < 0.1, -1.0, 1.0)
    fy = torch.where(torch.rand(b, generator=gen) < 0.1, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2] = sx * fx, tx
    theta[:, 1, 1], theta[:, 1, 2] = sy * fy, ty
    theta = theta.to(x.device).repeat_interleave(m, 0)
    grid = F.affine_grid(theta, (b * m, 1, h, w), align_corners=False)
    # sample in "ink = 1" space so that zero padding means blank paper
    out = 1 - F.grid_sample(1 - x.reshape(b * m, 1, h, w), grid, align_corners=False)
    return out.reshape(b, m, h, w)


def to_input(model: XVLADNet, items: torch.Tensor) -> torch.Tensor:
    """Turn pool items (uint8 patches ``[..., 32, 32]`` or tokens) into model input."""
    if model.kind == "tokens":
        return items.float()
    x = items.float() / 255.0 if items.dtype == torch.uint8 else items
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    return (x.unsqueeze(-3) - mean) / std


@torch.no_grad()
def embed_items(model: XVLADNet, items: np.ndarray | torch.Tensor, device,
                chunk: int = 1024) -> torch.Tensor:
    """One vector from all of a page's items, chunked (exact: the sums add up)."""
    items = torch.as_tensor(items)
    total = None
    for i in range(0, len(items), chunk):
        x = to_input(model, items[i:i + chunk].to(device))
        part = model.head.partial(model.features(x))
        total = part if total is None else total + part
    return model.head.finalize(total)


def retrieval_map(vectors: np.ndarray, writers: list[str]) -> tuple[float, float]:
    """Leave-one-out (mAP, Top-1) by cosine over L2-normalised rows."""
    sim = vectors @ vectors.T
    np.fill_diagonal(sim, -np.inf)
    lab = np.asarray(writers)
    aps, top1 = [], []
    for i in range(len(lab)):
        order = np.argsort(-sim[i], kind="stable")[:-1]
        rel = lab[order] == lab[i]
        if rel.any():
            hits = np.nonzero(rel)[0]
            aps.append(float(np.mean(np.arange(1, len(hits) + 1) / (hits + 1))))
            top1.append(float(rel[0]))
    return (float(np.mean(aps)), float(np.mean(top1))) if aps else (0.0, 0.0)


def _validate(model, pool, pages, val, n_items, device) -> tuple[float, float]:
    model.eval()
    vecs = torch.stack([embed_items(model, pool[i][:n_items], device) for i in val])
    model.train()
    return retrieval_map(vecs.cpu().numpy(), [pages[i].writer for i in val])


def train_xvlad(model: XVLADNet, pool: list[np.ndarray], pages: list[Page],
                cfg: TrainConfig, device, log=print) -> dict:
    """Train in place; leaves the best-on-validation weights loaded."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    train, val, held = split_writers(pages, cfg.val_writers, cfg.min_pages, cfg.seed)
    by_writer: dict[str, list[int]] = {}
    for i in train:
        by_writer.setdefault(pages[i].writer, []).append(i)
    writers = sorted(by_writer)
    if len(writers) < cfg.writers_per_batch:
        raise ValueError(f"only {len(writers)} training writers with >= {cfg.min_pages} pages")
    log(f"train: {len(writers)} writers / {len(train)} pages; "
        f"validation: {len(held)} writers / {len(val)} pages")

    model.to(device).train()
    weight = torch.nn.Parameter(torch.empty(len(writers), model.out_dim, device=device))
    torch.nn.init.xavier_uniform_(weight)
    opt = torch.optim.AdamW([*model.parameters(), weight], lr=cfg.lr,
                            weight_decay=cfg.weight_decay)

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return cfg.lr * (step + 1) / cfg.warmup
        t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1 + math.cos(math.pi * t))

    history, best, best_state = [], -1.0, None
    queue: list[int] = []
    running, t0 = 0.0, time.time()
    for step in range(cfg.steps):
        if len(queue) < cfg.writers_per_batch:
            queue = rng.permutation(len(writers)).tolist()
        chosen, queue = queue[:cfg.writers_per_batch], queue[cfg.writers_per_batch:]

        sets, labels = [], []
        for w in chosen:
            ids = by_writer[writers[w]]
            take = rng.permutation(ids)
            take = np.resize(take, cfg.samples_per_writer)          # repeats only if needed
            for i in take:
                items = pool[i]
                pick = rng.choice(len(items), cfg.set_size, replace=len(items) < cfg.set_size)
                sets.append(items[pick])
                labels.append(w)
        batch = torch.from_numpy(np.stack(sets)).to(device)
        y = torch.tensor(labels, device=device)
        if model.kind == "resnet18":
            batch = batch.float() / 255.0
            if cfg.augment:
                batch = augment_patches(batch, gen)
        x = to_input(model, batch)

        split = int(rng.choice(cfg.splits))
        if split > 1:
            x = x.reshape(x.shape[0] * split, x.shape[1] // split, *x.shape[2:])
            y = y.repeat_interleave(split)

        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        emb = model(x)
        arc = arcface_loss(emb, y, weight, cfg.arc_margin, cfg.arc_scale)
        tri = batch_hard_soft_triplet(emb, y)
        loss = arc + cfg.triplet_weight * tri
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += float(loss.detach())

        if (step + 1) % cfg.val_every == 0 or step + 1 == cfg.steps:
            done = (step % cfg.val_every) + 1
            record = {"step": step + 1, "loss": running / done, "lr": lr_at(step),
                      "minutes": (time.time() - t0) / 60}
            running = 0.0
            if val:
                record["val_map"], record["val_top1"] = _validate(
                    model, pool, pages, val, cfg.val_items, device)
                if record["val_map"] > best:
                    best = record["val_map"]
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
            history.append(record)
            log("  ".join(f"{k} {v:.4g}" for k, v in record.items()))

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"config": asdict(cfg), "history": history, "best_val_map": best,
            "train_writers": len(writers), "train_pages": len(train),
            "val_writers": held}
