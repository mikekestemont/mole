"""File-level entry points: train from labelled folders, embed a folder.

``embed_folder`` writes the same ``.npy`` + ``.mapping.json`` pair as
``mole embed``, so ``mole eval``, ``mole viz`` and an index read it unchanged.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mole.progress import track
from mole.xvlad import data as D
from mole.xvlad.model import XVLADNet, load_xvlad, save_xvlad
from mole.xvlad.train import TrainConfig, embed_items, train_xvlad


def _device(device: str | None):
    from mole.embed.extract import _pick_device

    return torch.device(device) if device else _pick_device()


def parse_data(spec: str) -> list[D.Page]:
    """``FOLDER`` or ``FOLDER=LABELS.csv``, optionally ``NAME:`` in front."""
    name = None
    if ":" in spec:
        name, spec = spec.split(":", 1)
    folder, _, labels = spec.partition("=")
    pages = D.labelled_pages(folder, labels or None, name=name)
    if not pages:
        raise ValueError(f"no labelled pages in {folder}")
    return pages


def train(data: list[str], out: str | Path, *, kind: str = "resnet18",
          pretrained: str | Path | None = None, backbone: str | Path | None = None,
          module: float | None = D.DEFAULT_MODULE, per_page: int = 512,
          intra_norm: str = "global", cfg: TrainConfig | None = None,
          device: str | None = None, workers: int = 4, log=print) -> Path:
    """Train X-VLAD on one or more labelled folders and save the checkpoint."""
    cfg = cfg or TrainConfig()
    out = Path(out)
    dev = _device(device)
    pages = [p for spec in data for p in parse_data(spec)]
    log(f"{len(pages)} labelled pages, {len({p.writer for p in pages})} writers")
    torch.manual_seed(cfg.seed)
    if kind == "tokens":
        if not backbone:
            raise ValueError("kind='tokens' needs the frozen ViT checkpoint (backbone)")
        source = D.TokenSource(backbone, dev)
        pool = D.token_pool(source, pages, per_page=per_page, seed=cfg.seed)
        model = XVLADNet("tokens", token_dim=source.meta["embed_dim"], intra_norm=intra_norm)
        inputs = {"backbone": str(backbone), "backbone_id": source.meta["model_id"]}
        del source
    else:
        if not pretrained:
            log("WARNING: no ImageNet weights given; the ResNet-18 starts from scratch")
        pool = D.patch_pool(pages, per_page=per_page, module=module, seed=cfg.seed,
                            workers=workers)
        model = XVLADNet("resnet18", pretrained=pretrained, intra_norm=intra_norm)
        inputs = {"module": module, "pretrained": str(pretrained or "")}

    report = train_xvlad(model, pool, pages, cfg, dev, log=log)
    meta = {**inputs, "data": data, "trained": _dt.datetime.now().isoformat(timespec="seconds")}
    save_xvlad(out, model, meta)
    out.with_suffix(".train.json").write_text(json.dumps({**meta, **report}, indent=2))
    log(f"saved {out} (best validation mAP {report['best_val_map']:.4f})")
    return out


def embed_folder(checkpoint: str | Path, input_dir: str | Path, output: str | Path, *,
                 max_items: int = 2048, device: str | None = None,
                 backbone: str | Path | None = None, workers: int = 4) -> np.ndarray:
    """One vector per image of ``input_dir``. No codebook, no collection statistics."""
    model, meta = load_xvlad(checkpoint)
    dev = _device(device)
    model.to(dev)
    paths = D.list_images(input_dir)
    if not paths:
        raise ValueError(f"no images in {input_dir}")
    rows = []
    if model.kind == "tokens":
        source = D.TokenSource(backbone or meta["backbone"], dev)
        if source.meta["model_id"] != meta["backbone_id"]:
            raise ValueError(f"aggregator was trained on {meta['backbone_id']}, "
                             f"not {source.meta['model_id']}")
        for p in track(paths, description="x-vlad"):
            rows.append(embed_items(model, source(p), dev).cpu().numpy())
    else:
        pages = [D.Page(p, "") for p in paths]
        step = 256                                    # bounds memory for big folders
        for i in range(0, len(pages), step):
            pool = D.patch_pool(pages[i:i + step], per_page=max_items, module=meta["module"],
                                workers=workers if len(pages) > 8 else 1)
            rows += [embed_items(model, items, dev).cpu().numpy() for items in pool]

    matrix = np.stack(rows).astype(np.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output.with_suffix(".npy"), matrix)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()[:8]
    sidecar = {"model_id": f"xvlad-{model.kind}@{digest}", "pooling": "xvlad",
               "dim": int(matrix.shape[1]), "max_items": max_items,
               "script_module": meta.get("module"),
               "rows": [{"row": i, "image": str(p)} for i, p in enumerate(paths)]}
    output.with_suffix(".mapping.json").write_text(json.dumps(sidecar, indent=2))
    return matrix
