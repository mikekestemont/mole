# MOLE — recommended workflow

The end-to-end pipeline and the exact commands, in order. This is the operational
companion to `ARCHITECTURE.md` (which covers design/decisions). Keep it current as
phases land.

Legend: ✅ available now · 🚧 coming (Phase 4+).

```
raw pages ──▶ [prep] ──▶ zones.json ──▶ [augview] (inspect)
                                    └──▶ [train] ──▶ checkpoint ──▶ [embed] ──▶ [eval]
```

---

## 0. Install (once)

Training + embedding env (CPU works for prep/augview/embed; GPU for training):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
pip install 'mole[detect]'      # Manicule + YOLO text-zone detectors (ultralytics + HF hub)
# On the CUDA server, install matching torch wheels — see README.
```

## 1. Put images in a dataset folder ✅

A dataset is just a folder of freely named images (`data/<name>/`). Optionally add a
partial `labels.csv` (`filename,hand_id[,confidence][,source][,notes]`) — used only
by `eval` and supervised training, never by self-supervised training.

## 2. `prep` — detect + store the text zone ✅

Runs the detector ONCE and writes `zones.json` (coordinates + detections, stamped
with model) into the dataset folder. No images are duplicated.

```bash
mole prep data/samples                       # → data/samples/zones.json (+ QC)
# options: --method manicule|yolo|heuristic  --padding 16  --conf 0.25  --sample N
#          --padding-frac 0.05  (pad by a share of the SHORT side when that is
#                                larger than --padding; for mixed-resolution corpora)
#          --write-crops DIR   (opt-in: also materialise cropped images)
#          --zones-out PATH    (default: <input_dir>/zones.json)
```

Artifacts: `data/samples/zones.json`, `outputs/prep_qc.html`.

**Padding is a coverage dial, and coverage is the metric that matters** — a zone with
extra background is nearly free (the foreground filter drops blank parchment anyway),
while a zone that clips text destroys writer signal nothing downstream can recover. On
a corpus whose pages span 500–6600 px, prefer `--padding-frac`: matched for coverage,
it over-crops the small pages far less than the equivalent absolute `--padding`.

### The default detector: Manicule

Pierre Brochard's Manicule (YOLO26x-seg, CC0, https://zenodo.org/records/21243273),
fine-tuned on 376 of our annotated pages (fragments, charters, codices). It outlines
each text block separately, so columns stay apart in `detections` (label, score, box,
outline); the page's `bbox` is their union. The weights (142 MB) are fetched on first
use into `~/.cache/mole/manicule/`; use `$MOLE_MANICULE_WEIGHTS` or `--manicule-weights`
for your own.

On the 66 held-out pages, share of annotated blocks matched at IoU >= 0.8 (fragments,
28 blocks / charters and codices, 63 blocks): published Manicule 64 % / 98 %, fine-tuned
79 % / 95 %, with blocks outside the annotations (mostly rulers) down from 29 to 2.
Known gaps: very faint or sideways strips, and two charters photographed on top of each
other come out as one block.

### Other fine-tuned zone detectors

`scripts/ls_to_yolo.py` + `scripts/train_zone_obb.py` produce an OBB detector emitting
a single `MainZone` class (the Label Studio class name), which is in `ZONE_FAMILIES`
alongside `Text`:

```bash
mole prep data/frags --yolo-weights runs/zones/frag-obb-v2/train/weights/best.pt \
    --padding-frac 0.05
```

### 2b. Binarize + normalize the script scale ✅

Camera photographs of manuscripts differ in two ways that have nothing to do with the
hand: **tone** (parchment colour, lighting, microfilm vs. colour) and **scale** (how many
pixels one letter is, which is set by camera distance and DPI, not by the scribe). Both
are removed here, before any windowing.

```bash
# tone: percentile stretch (p2→20, p98→255) then adaptive Sauvola → black ink on white
mole prep data/samples --binarize sauvola --binarize-out data/samples-bin

# skip the stretch (already-contrast scans, or A/B against the default)
mole prep data/samples --binarize sauvola --no-stretch --binarize-out data/samples-bin
```

The stretch is a per-page linear map of the interior 2nd–98th gray percentiles onto a
fixed ink/paper range. It costs a histogram, so it scales to other archives with no
training. Already-bitonal pages are left alone. When `zones.json` is present, the
percentiles are estimated inside the text-zone box so a black mount does not set the
black point. `--no-stretch` turns it off.

```bash
# learned binarization: DocRes on the same stretched grey page, Sauvola as fallback
mole prep data/samples --binarize docres --binarize-out data/samples-bin
```

[DocRes](https://github.com/ZZZHANG-jx/DocRes) (Zhang et al., CVPR 2024, MIT) is a
document-restoration network; mole uses its binarization task. On parchment it removes
grain, stains, shadows and dark page edges that Sauvola keeps, with strokes intact. On
pale or heavily stained pages it can lose most of the ink. Sauvola therefore still runs on
every page: it measures the script module, and its bitmap is kept wherever DocRes retains
less than 30 % of Sauvola's ink inside the text zone (`--docres-min-ink`). The choice per
page, with both ink shares, lands in `binarize.csv`.

The weights (`docres.pkl`, 183 MB) are fetched once into `~/.cache/mole/docres/` and checked
against a fixed SHA-256; `--docres-weights` or `$MOLE_DOCRES_WEIGHTS` points to a local copy.
Pages run in 1,024 px tiles: a few seconds per page on a GPU or Apple MPS, minutes on CPU.
On MPS the first page adds a few minutes of kernel compilation.

```bash
# by default every page is flattened and resampled to a constant script module
mole prep data/samples --binarize sauvola --binarize-out data/samples-bin
# keep the original scale instead, e.g. for a model or codebook made at that scale
mole prep data/samples --binarize sauvola --binarize-out data/samples-bin \
    --normalize-scale none
# and leave curved lines as they are, too (as before December 2026)
mole prep data/samples --binarize sauvola --binarize-out data/samples-bin \
    --normalize-scale none --no-flatten
```

**Flattening** warps the page so that its text lines run level, using the lines Manicule
finds. Columns of pixels only move up or down, so letters are never rotated and no text is
lost or repeated; the wedges this leaves at the top and bottom stay white. Pages without
usable lines are left alone. `flatten.csv` in the output folder lists how far the lines of
each page drifted before and after, in line heights. On four charter collections the gain in
writer retrieval was small (at best +0.01 mAP), with no loss beyond chance (`mole.prep.flatten`).

The **script module** is the height of the body of the writing (roughly the x-height).
`straight` measures it as Tim Raven's *line body*: Manicule finds the text lines, each line
is straightened, and the height of its ink band is taken at half its peak; the page's value
is the median over the lines, longer lines counting more. Curved and slanting lines are
therefore no problem. The page is then resampled from the *grayscale* original before
re-thresholding, so the ink stays clean rather than being rescaled as a bitmap.

Other measures: `lines` (nearly the same, in narrow strips, without a detector), `profile`
(the old default, which folds the whole page onto one line and suffers from curved lines) and
`word` (word blobs, for ablation). Their numbers are **not interchangeable**: a target belongs
to the measure it was made with. mole records the two together and measures again when they
do not match. Codebooks from before December 2026 keep using `profile`.

This matters because a 224px window is a *physical* crop: at 12px/letter it sees a
paragraph, at 40px/letter a few characters. `--max-side` does **not** substitute for it —
that normalizes page size, and two pages of equal pixel size can still hold script at
wildly different scales. Note that normalizing may **upscale** pages past `--max-side`.

The default target is a line body of 11.7 px, the scale the encoder was trained at. It is the
same for every corpus, so corpora prepared separately can be compared. In a corpus whose script
is already about that size, scaling changes little.

For another shared scale, measure the corpora first and pass one target:

```bash
mole scale-target data/leroy data/sluis-bin data/brackley-2350   # prints a pooled median
mole prep data/leroy --binarize sauvola --binarize-out data/leroy-bin \
    --target-module 14.0
```

Artifacts: the binarized folder, plus `scale.json` inside it recording the target, the
method, and each page's module before/after. The QC sheet gains per-page module and
scale-factor columns and a header line reporting the collapse (spread before → after).

Downstream this is automatic: `mole embed` reads `scale.json` and skips re-measuring
pages `prep` already normalized. For a corpus that was *not* prepped this way, normalize
at embed time instead — and pin the target into a codebook so every later embed inherits
it:

```bash
mole codebook <ckpt> data/train outputs/cb.npy --scale-target auto   # records the target
mole embed <ckpt> data/new outputs/new.npy --codebook-from outputs/cb.npy   # applies it
mole embed <ckpt> data/new outputs/new.npy --no-scale-normalize            # or opt out
```

**Check it worked.** Re-run `mole scale-target` on the normalized folders: the per-corpus
medians should sit on the target, and the internal IQR/median spread should collapse too.
Measured on 60-page samples of three corpora, normalized to 45.4px:

| corpus | median before | after | spread before | after |
|---|---:|---:|---:|---:|
| leroy-bin | 27.8 | 45.5 | 0.31 | 0.02 |
| legacy utrecht | 45.4 | 45.4 | 0.45 | 0.03 |
| brackley-set | 58.2 | 45.5 | 0.23 | 0.01 |

A 2.1× spread between corpora becomes 1.00×, and — the part that matters more — the
variation *within* each corpus drops by an order of magnitude, so it is genuinely
per-page, not a per-corpus constant. Note that the (now retired) Utrecht dump was the median corpus and so
barely moves overall, yet its internal spread still falls from 0.45 to 0.03.

Then confirm retrieval did not regress, comparing like with like
(`mole eval outputs/emb.npy data/<dataset> --cross-doc-only --topk 1,5`), and skim the QC
sheet for pages with an implausible factor. The same handful of pages is reported
unmeasurable before and after (3/4/1 above) — those are failed binarizations or blank
leaves, and they are passed through untouched rather than guessed at.

## 3. Inspect / re-view the QC sheet ✅

Open `outputs/prep_qc.html` in a browser (original + detections | chosen zone | crop).

**Re-run the QC without re-detecting** (fast, no GPU — reuses `zones.json`):

```bash
mole prep data/samples --from-zones --qc outputs/prep_qc.html
```

Use this after tweaking `zones.json` by hand, or just to re-open the view. To change
the crop (e.g. more padding), re-run step 2 with a new `--padding` (re-detects), or
edit the bboxes in `zones.json` and re-run `--from-zones`.

## 4. `augview` — inspect augmentations ✅

Auto-loads `zones.json`, so windows are sampled only from inside the text zone.

```bash
mole augview data/samples --output outputs/augview.html --n-images 6 --n-views 6
# --preset mild|default|aggressive   --window-size 512   --no-zones (sample whole page)
```

Artifact: `outputs/augview.html`. Locked defaults: preset `mild`, window 512.

## 5. `train` — self-supervised pretraining ✅

Single-GPU-first (CUDA / MPS / CPU), mixed precision on CUDA. Reads `zones.json`
per dataset so windows come from the text zone. Seamless step-level resume:
Ctrl-C checkpoints cleanly; re-running auto-resumes from the run dir.

```bash
# GPU server — real training (vit_small, batch 128):
mole train configs/pretrain.yaml --output-dir runs/base_v1
mole train configs/pretrain.yaml --output-dir runs/base_v1        # auto-resumes
mole train configs/pretrain.yaml --set optim.lr=1e-4 --set train.epochs=50

# Laptop (CPU/MPS) — fast pipeline/resume sanity check only (~seconds):
mole train configs/smoke.yaml --output-dir runs/smoke

# Warm-start from an ORIGINAL AttMask/iBOT checkpoint (e.g. Raven's) or a mole one:
# loads weights only, adopts the source's architecture, starts a fresh run at step 0.
mole train configs/pretrain.yaml --output-dir runs/base_v1 --init-from /path/to/raven_checkpoint.pth
```

`--init-from` accepts a mole checkpoint, an original AttMask/iBOT run, or a bare
extracted-backbone checkpoint (`{"state_dict": …}`, what Raven ships). It rebuilds a
matching model — architecture from the checkpoint's `config`/`args`, or **inferred from
the weights** when there's no metadata — loads the backbone (heads re-initialise), and
reports what loaded vs. re-initialised. It is weight-only (not optimizer/RNG) and starts
a fresh run at step 0; re-running the same command resumes, but pointing it at a stale
dir errors rather than silently ignoring. Embed a foreign checkpoint directly too:
`mole embed /path/to/raven_checkpoint.pth data/samples outputs/raven.npy` (sidecar stamps
`source: foreign-import`) — handy to sanity-check the source model before a long run.

> If a run diverges (loss → NaN/Inf) it stops with a clear `[mole] ERROR` and guidance
> (Apple **MPS** is numerically unreliable for this — train on **CUDA**; or lower the LR;
> or start from a fresh `--output-dir`). Nothing is saved on divergence.

> The production config is heavy (vit_small on ~768 image-forwards/step) — run it on
> the GPU server, not a laptop. Use `configs/smoke.yaml` (vit_tiny, batch 16) locally.

Artifacts in the run dir: `checkpoint.pth` (rolling), `checkpoint_epochNNNN.pth`,
`manifest.json`, `config.json`, `log.txt`, and TensorBoard `events.out.tfevents.*`.
`--mode continual` (replay) lands in Phase 7; today it trains like scratch.

### Monitoring with TensorBoard

Training writes scalars into the run dir automatically: `loss/total`, `loss/cls`,
`loss/patch`, and the `sched/*` schedules (lr, weight_decay, momentum_teacher). Watch
them live — on the training machine, or locally after copying a run dir down:

```bash
tensorboard --logdir runs           # then open http://localhost:6006
```

Point `--logdir` at the parent (`runs`), not one run, so multiple runs overlay for
comparison. On the remote GPU box, tunnel the port over your VPN/SSH session:

```bash
ssh -L 6006:localhost:6006 you@gpu-server   # then run tensorboard on the server
```

Cadence is `train.tb_every_steps` (default 10); disable entirely with
`--set train.tensorboard=false`. There is **no early stopping** (per Raven's advice —
the model keeps improving); just watch `loss/total` trend down over a long run.

**Embedding projector.** Every `train.projector_every_epochs` (default 5) a snapshot of
document embeddings is logged to TensorBoard's **PROJECTOR** tab (interactive PCA / t-SNE
/ UMAP). Each snapshot is a step in the dropdown, so you can flip through them and watch
structure emerge as training proceeds; hovering shows the page thumbnail. Points carry a
`hand` / `dataset` / `file` metadata column — colour by `hand` once a `labels.csv` exists
(same-hand pages should cluster), or by `dataset` meanwhile. Tuning:
`--set train.projector_max_images=500`, `--set train.projector_every_epochs=2`, or
`--set train.projector=false` to turn it off. Works with or without labels.

## 6. `embed` — extract embeddings ✅ (Phase 5)

Loads the checkpoint's teacher ViT, samples zone-aware windows, resizes them
deterministically to `model_size`, pools, and writes `.npy` (or `.parquet`) plus a
lineage-stamped `<out>.mapping.json` sidecar. CPU/MPS/CUDA (auto).

```bash
# mean over patch tokens (default), L2-normalised page vectors
mole embed runs/base_v1/checkpoint.pth data/samples outputs/emb.npy --pooling mean

# other poolings; vlad saves a reproducible <out>.codebook.npy bound to the model id
mole embed <ckpt> data/samples outputs/emb.npy --pooling cls
mole embed <ckpt> data/samples outputs/vlad.npy --pooling vlad --vlad-clusters 64 --seed 0
mole embed <ckpt> data/samples outputs/patches.npy --pooling patches   # raw per-patch rows

# optional PCA-whitening; force device; override embed geometry
mole embed <ckpt> data/samples outputs/emb.npy --whiten --device cpu --set window_size=384
```

## 7. `eval` ✅ / `models` 🚧 (Phase 6)

```bash
# Writer-retrieval benchmark (leave-one-out): mAP, macro-mAP, Top-k, and a
# cross-dataset breakdown when labels span >1 dataset. Writes <emb>.eval.json.
mole eval outputs/emb.npy data/<dataset>            # cosine ranking (default)
mole eval outputs/emb.npy data/<dataset> --metric euclidean --topk 1,5,10

mole models list                                    # lineage tree (still 🚧)
```

Labels come from each dataset's `labels.csv` (`filename,hand_id`); only labeled
images are scored, matched by dataset folder + basename. Relevance = same
`hand_id`. Historical-WI reproduction: arrange the test set as a dataset folder
with `hand_id` = writer ID and embed with the Raven-parity VLAD flags
(`--pooling vlad --vlad-clusters 100 --foreground --no-vlad-intra-norm`).
The binarized HWI images are white-on-black, so train with `--set data.invert=true`
(recorded in the checkpoint; `mole embed` inherits it — or force with `--invert`)
to put them in the black-on-white regime the foreground filter assumes.

VLAD codebook: by default it is fit on the set being embedded (transductive). To
fit on the **training** split and apply to test (Raven's protocol), embed the
train set first (that saves `<out>.codebook.npy`), then pass it to the test embed
with `--codebook-from <train>.codebook.npy`.

### Two levers for a new / hard collection (from `VLAD_ADAPTATION_RESULTS.md`)

When you add an archive to a frozen index, or want to squeeze a hard collection, two
cheap embed-time levers help — most on the hardest sets, and they stack:

1. **Vocabulary adaptation** (`mole codebook --adapt-from`): move a frozen codebook's
   centres onto the new archive without re-clustering (keeps cell identities, so the
   space stays coherent). Worth ~+0.036 macro on average, biggest on hard collections.
2. **Intra-normalization** (`mole embed --vlad-intra-norm`): a burstiness fix. **Opt-in,
   not the default** — it lifts *skewed* collections with a dominant hand a lot
   (Flanders +0.09..+0.13, Utrecht +0.06) but mildly *hurts* balanced ones (e.g. Leroy),
   so turn it on per collection, not globally. All embeddings in one index must agree on
   the flag (the embed guard warns if they don't).

```bash
# adapt the frozen universal codebook to a new archive, then embed with both levers
mole codebook <ckpt> data/new-bin --adapt-from outputs/universal.codebook.npy \
    --out outputs/new.adapt.codebook.npy --set window_size=224 --set overlap=0
mole embed <ckpt> data/new-bin outputs/new.npy --pooling vlad \
    --codebook-from outputs/new.adapt.codebook.npy --vlad-intra-norm \
    --set window_size=224 --set overlap=0
```

On the one-dominant-hand Flanders set this stack ran macro 0.397 → 0.598 end to end.
Skip `--vlad-intra-norm` for balanced collections (macro ≈ micro, no dominant hand).

3. **Generalized max pooling** (`mole embed --vlad-pooling gmp [--gmp-gamma 1000]`):
   replaces each cluster's residual *sum* with the ridge solution of `R ξ = 1` (Murray &
   Perronnin, CVPR 2014), so every descriptor gets one vote and a burst of near-identical
   patches cannot own a cluster block. Raven's own VLAD class defaults to this
   (`gmp=True, gamma=1000`) although the paper never mentions it and his released
   inference script uses sum — status: **under test** (Tim's suggestion, 2026-09-19).
   Independent of the codebook (`--codebook-from` works with either pooling), but a
   whitening must be refit per pooling, and the whole index must agree (guarded).
   Measure it CPU-side first: `python scripts/run_gmp_ab.py runs/sup_tokens_full
   --gammas 10 100 1000 10000` sweeps the gamma on every archive in a token cache.

## 8. `cross` — the same scribe in more than one archive? ✅

Several archives embedded in ONE space (one checkpoint, one codebook with a pinned
script module, one intra-norm setting — `mole embed` over a symlink pool, or several
`.npy` from the same run) are searched for cross-archive hand candidates. There is no
ground truth for that, so the sheet asks and the reviewer decides. Full design and
the Phase A runbook: `CROSS_ARCHIVE_PLAN.md`.

```bash
POOL=data/cross-pool bash scripts/assemble_pooled.sh data/a-bin data/b-bin data/c-bin
mole codebook <ckpt> data/cross-pool --out outputs/cross/fit.codebook.npy --scale-target auto
mole embed <ckpt> data/cross-pool outputs/cross/pool.npy --pooling vlad \
    --codebook-from outputs/cross/fit.codebook.npy --vlad-intra-norm
mole cross outputs/cross/pool.npy --limit 12 --min-confidence 0.5      # → pool.cross.html + .json
mole cross a.npy b.npy c.npy --out x.cross.html                        # or stack files (same model)
```

The header reports the **domain gap**: how often a page's nearest neighbour comes
from its own archive, raw and after per-archive centering, once over all pages and
once with the page's own scribe masked (the archive signature proper). Three tabs,
the document pair as the unit: **page pairs** (mutual cross-archive nearest
neighbours by CSLS), **page → foreign hand** (top-2 mean to a hand of another
archive, the best hand at home beside it), **hand pairs** (ranked by their two
strongest cross-document matches; flip the left hand's pages with `[` / `]`). Every
score stands beside the within-archive reference — the share of same-hand and of
different-hand pairs inside an archive it exceeds — as a yardstick, never a filter.
`--limit` is per list **per archive pair** (every pair keeps its own top N, so one
dominant pair cannot crowd out the rest) and the sheet has an archive-pair selector
under the tabs. Sibling scans never vouch; near-identical images land in a separate
duplicates tab.

---

## Artifact locations (all git-ignored)

| Artifact | Path |
|---|---|
| datasets (+ `zones.json`, `labels.csv`) | `data/<name>/` |
| prep QC sheet, augview grid | `outputs/` |
| optional materialised crops | wherever `--write-crops` points |
| training runs / checkpoints | `runs/` |
| models registry | `models/` |
