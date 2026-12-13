# X-VLAD in mole: one short, learned vector per page

Method of Tim Raven, Tim Hallyburton and Gernot A. Fink, "Writer Retrieval at
Scale", ICDAR 2026 (code: https://github.com/Traven16/writer-retrieval-at-scale).
`src/mole/xvlad/` is written from the paper's equations; it contains none of the
authors' code (their repository carries no licence).

## The method in short

| | mole's VLAD (Raven et al., ICDAR 2024) | X-VLAD (ICDAR 2026) |
|---|---|---|
| Encoder | ViT-S/16, self-supervised | ResNet-18 (ImageNet), trained with labels |
| Input | 224 px windows | sets of 32 px patches centred on ink |
| Aggregation | k-means codebook (100), residual sums | 4 learned heads, each keeps or bins a patch |
| Per-collection fitting | codebook (and PCA) | none |
| Vector | 38,400-d, or 384-d after PCA | 256-d |
| Writer labels | none | required for training, not for use |

Each head projects a local feature to 64 dimensions and gives it a "keep" share
between 0 and 1 (a softmax against two "bin" modes). The head's output is the
keep-weighted sum of all features of the page. The four sums are concatenated
and L2-normalised. There are no centroids and no residuals, despite the name.

Training: ArcFace (margin 0.2, scale 64) plus 10 x batch-hard soft-margin
triplet loss, several writers per batch, each sample a set of patches from one
page, sometimes split into halves or quarters.

The labels are the price. The authors train on 24,538 writer proxies (FormWR) or
the HisFrag20 training writers (about 7,800).

## Use

```bash
mole xvlad train hwi-train=hwi.csv charters/ --out xvlad.pt --pretrained resnet18-f37072fd.pth
mole xvlad embed xvlad.pt pages/ pages.npy
mole eval pages.npy pages/
```

Input is binarised pages (either polarity). Pages are resampled to a common text
height (`--module`, the estimate of `mole prep`), because a 32 px patch must
cover the same amount of writing everywhere.

`--kind tokens --backbone <vit.pth>` is a mole variant, not the authors' method:
only the aggregator is trained, on the patch tokens of a frozen mole ViT.

## Where this differs from the paper

- **No full-page fine-tuning.** The paper pretrains on patches and then
  fine-tunes on 1568x1120 pages. That stage is not implemented; pages are
  embedded from up to 2,048 ink patches, which is what the authors do for
  HisFrag20 fragments.
- **Ink patches come from the binarised page**, not from a handwriting detector
  (FormWR) or an edge heuristic (HisFrag20).
- **No colour augmentation** (the input is binary).
- **Text-height normalisation** is added.
- **Smaller batches**: 16 sets of 64 patches, against 128 sets.
- **Intra-normalisation.** The paper says L2 per head, then L2 over the whole
  vector. The released forward pass normalises after concatenating the heads,
  which with one kept cluster is a single L2. `--intra-norm global` (default)
  follows the code, `head` follows the text.

## Results: Historical-WI test (13 December 2026)

3,600 pages, 720 writers, none of them in the 394-writer training set. Codebook,
PCA and X-VLAD head were all fitted on the training pages only. Frozen mole ViT
(`raven_checkpoint.pth`), native resolution, binarised pages.

| Page vector | Size | mAP | Top-1 |
|---|---|---|---|
| VLAD-100, PCA-whitened | 384 | **0.792** | 0.902 |
| VLAD-100, PCA-whitened | 256 | 0.783 | 0.894 |
| VLAD-100, raw | 38,400 | 0.775 | 0.899 |
| X-VLAD head on frozen ViT tokens (`--kind tokens`) | 256 | 0.712 | 0.870 |
| Mean of the ViT tokens | 384 | 0.684 | 0.854 |

- VLAD with PCA-384 matches mole's recorded result for the same setup (0.792
  against 0.795).
- The trained X-VLAD head closes about a quarter of the gap between mean
  pooling and VLAD (+0.028 of 0.108), and stays 0.071 below VLAD at the same
  size. This is one seed and one configuration (3,000 steps, about 75 seconds of
  training), with the checkpoint chosen on the small validation set below.
- The 256-d X-VLAD line is mole's variant (trained aggregator on a frozen ViT),
  not the authors' method. The paper's own model (ResNet-18 from ImageNet) was not run on the test set.
  On 39 held-out training writers it reached 0.600 mAP where VLAD reached 0.937
  (text height 20 px; 14 px gave 0.564, 28 px 0.561).
- On those 39 writers the token head (0.939), VLAD (0.937) and mean (0.932) were
  indistinguishable: a 117-page gallery is too small to rank methods.

Reading (interim): with 394 training writers, X-VLAD does not replace VLAD. The published
model is trained on far more writers (24,538 FormWR proxies or about 7,800
HisFrag20 writers); these numbers measure the method under label scarcity, not
the published checkpoints.
