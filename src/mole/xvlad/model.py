"""X-VLAD: a learned aggregator giving one short vector per page.

Method of Tim Raven, Tim Hallyburton and Gernot A. Fink, "Writer Retrieval at
Scale", ICDAR 2026 (https://github.com/Traven16/writer-retrieval-at-scale).
Written from the paper's equations 3-6; no code of the authors' is included.

Unlike VLAD there is no k-means codebook and no PCA fitted on a collection. Each
of N heads projects a local feature to d dimensions and decides, by a softmax
over one "keep" mode and g "bin" modes, how much of that feature to keep::

    z_i = P x_i                      (eq. 3)
    s_im = w_m . z_i + b_m           (eq. 4)
    a_i = softmax_m(s_i)             (eq. 5)
    v = sum_i a_i0 z_i               (eq. 6)

The page vector is the L2-normalised concatenation of the N head sums (256-d for
N=4, d=64). Because ``v`` is a sum, features can be fed in chunks and the sums
added: the result is exactly that of one pass over all of them.

Labels are needed to TRAIN the aggregator (and the encoder), not to use it.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# "global": one L2 norm over the concatenated heads, which is what the authors'
# released forward pass does. "head": L2 per head first, as the paper's text says.
INTRA_NORMS = ("global", "head")

KINDS = ("resnet18", "tokens")


class XVLAD(nn.Module):
    """N single-cluster heads with reject modes over a set of local features."""

    def __init__(self, in_dim: int = 256, heads: int = 4, head_dim: int = 64,
                 ghosts: int = 2, intra_norm: str = "global"):
        super().__init__()
        if intra_norm not in INTRA_NORMS:
            raise ValueError(f"intra_norm must be one of {INTRA_NORMS}, got {intra_norm!r}")
        self.heads, self.head_dim, self.ghosts = heads, head_dim, ghosts
        self.intra_norm = intra_norm
        self.out_dim = heads * head_dim
        self.proj = nn.Linear(in_dim, heads * head_dim)           # the N matrices P, stacked
        self.assign_w = nn.Parameter(torch.empty(heads, 1 + ghosts, head_dim))
        self.assign_b = nn.Parameter(torch.zeros(heads, 1 + ghosts))
        nn.init.trunc_normal_(self.assign_w, std=head_dim ** -0.5)

    def local(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x [..., M, in_dim]`` -> (projections ``[..., M, H, d]``, keep ``[..., M, H]``)."""
        z = self.proj(x).unflatten(-1, (self.heads, self.head_dim))
        s = torch.einsum("...hd,hkd->...hk", z, self.assign_w) + self.assign_b
        return z, s.softmax(dim=-1)[..., 0]

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """Unnormalised head sums ``[..., H, d]``; sums of chunks add up (eq. 6)."""
        z, keep = self.local(x)
        return (keep.unsqueeze(-1) * z).sum(dim=-3)

    def finalize(self, sums: torch.Tensor) -> torch.Tensor:
        if self.intra_norm == "head":
            sums = F.normalize(sums, dim=-1)
        return F.normalize(sums.flatten(-2), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.finalize(self.partial(x))


class XVLADNet(nn.Module):
    """A local-feature encoder plus :class:`XVLAD`.

    ``resnet18``: the paper's encoder. ImageNet ResNet-18 with a 3x3 stem and no
    max-pool (total stride 8), one pooled feature per 32 px handwriting patch.

    ``tokens``: a mole variant, NOT the paper's method. The input is the patch
    tokens of a frozen ViT, so only the aggregator is trained.
    """

    def __init__(self, kind: str = "resnet18", *, feat_dim: int = 256, heads: int = 4,
                 head_dim: int = 64, ghosts: int = 2, dropout: float = 0.3,
                 intra_norm: str = "global", token_dim: int = 384,
                 pretrained: str | Path | None = None):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.kind = kind
        self.config = dict(kind=kind, feat_dim=feat_dim, heads=heads, head_dim=head_dim,
                           ghosts=ghosts, dropout=dropout, intra_norm=intra_norm,
                           token_dim=token_dim)
        if kind == "resnet18":
            import torchvision

            net = torchvision.models.resnet18()
            if pretrained:
                net.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
            net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
            net.fc = nn.Identity()
            self.encoder, enc_dim = net, 512
        else:
            self.encoder, enc_dim = nn.Identity(), token_dim
        self.dropout = nn.Dropout(dropout)
        self.reduce = nn.Linear(enc_dim, feat_dim)
        self.head = XVLAD(feat_dim, heads, head_dim, ghosts, intra_norm)
        self.out_dim = self.head.out_dim

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Local features ``[n, feat_dim]`` from ``n`` patches or ``n`` tokens."""
        return self.reduce(self.dropout(self.encoder(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, M, ...]`` (B sets of M patches or tokens) -> ``[B, out_dim]``."""
        b, m = x.shape[:2]
        feats = self.features(x.flatten(0, 1))
        return self.head(feats.unflatten(0, (b, m)))


def arcface_loss(emb: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor,
                 margin: float = 0.2, scale: float = 64.0) -> torch.Tensor:
    """Additive angular margin softmax (Deng et al., CVPR 2019)."""
    cos = (F.normalize(emb, dim=1) @ F.normalize(weight, dim=1).T).clamp(-1 + 1e-6, 1 - 1e-6)
    target = torch.cos(torch.acos(cos) + margin)
    logits = torch.where(F.one_hot(labels, weight.shape[0]).bool(), target, cos)
    return F.cross_entropy(logits * scale, labels)


def batch_hard_soft_triplet(emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Batch-hard triplet loss with a soft margin (Hermans et al., 2017)."""
    emb = F.normalize(emb, dim=1)
    # cdist has no MPS backward in every torch version; the unit-norm identity does.
    dist = (2 - 2 * emb @ emb.T).clamp_min(1e-12).sqrt()
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    pos = dist.masked_fill(~(same & ~eye), float("-inf")).max(1).values
    neg = dist.masked_fill(same, float("inf")).min(1).values
    valid = torch.isfinite(pos) & torch.isfinite(neg)
    if not valid.any():
        return emb.sum() * 0.0
    return F.softplus(pos[valid] - neg[valid]).mean()


def save_xvlad(path: str | Path, model: XVLADNet, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": "mole-xvlad-1", "config": model.config, "state_dict": state,
                "meta": meta}, path)
    return path


def load_xvlad(path: str | Path) -> tuple[XVLADNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("format") != "mole-xvlad-1":
        raise ValueError(f"{path} is not a mole X-VLAD checkpoint")
    model = XVLADNet(**blob["config"])
    model.load_state_dict(blob["state_dict"])
    return model.eval(), blob["meta"]
