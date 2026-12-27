"""MOLE command-line interface.

Every command maps to a documented function in the Python API (feature parity).
During the phased build, commands whose backing phase has not landed yet print a
clear "not implemented" notice and exit cleanly, so ``mole --help`` and each
subcommand's ``--help`` render fully from day one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from mole import __version__
from mole.data.augment import AugPreset
from mole.embed.pooling import Pooling

app = typer.Typer(
    name="mole",
    help="Continual self-supervised handwriting embeddings for premodern documents.",
    no_args_is_help=True,
    add_completion=False,
)
models_app = typer.Typer(help="Inspect the model lineage registry.", no_args_is_help=True)
app.add_typer(models_app, name="models")
sup_app = typer.Typer(help="Supervised metric learning (masked-SupCon head).",
                      no_args_is_help=True)
app.add_typer(sup_app, name="sup")
xvlad_app = typer.Typer(help="X-VLAD (Raven et al., ICDAR 2026): a learned 256-d page "
                             "vector, no codebook. Training needs writer labels.",
                        no_args_is_help=True)
app.add_typer(xvlad_app, name="xvlad")

console = Console()


def _todo(command: str, phase: int) -> None:
    """Report that a command's implementation phase has not landed yet."""
    console.print(
        f"[yellow]⏳ `mole {command}` is scaffolded but not implemented yet "
        f"(lands in Phase {phase}).[/yellow]"
    )
    raise typer.Exit(code=1)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"mole {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True,
        help="Show the mole version and exit.",
    ),
) -> None:
    """MOLE — continual self-supervised embeddings for premodern handwriting."""


# --------------------------------------------------------------------------- prep
@app.command()
def prep(
    input_dir: Path = typer.Argument(..., help="Folder of page images to preprocess."),
    zones_out: Optional[Path] = typer.Option(None, help="zones.json path (default: <input_dir>/zones.json)."),
    method: str = typer.Option(
        "manicule", help="Detector: 'manicule' (default) or 'yolo' (both need mole[detect]), or "
                         "'heuristic'. Giving --yolo-weights selects 'yolo'."),
    padding: int = typer.Option(16, help="Padding (px) around the detected text zone."),
    padding_frac: float = typer.Option(
        0.0, "--padding-frac",
        help="Pad by this share of the page's SHORT side instead, when that is larger "
             "than --padding (0 = off). Use it when a corpus mixes resolutions: a fixed "
             "px margin that suits a 6000 px scan clips text off a 500 px one. ~0.02 "
             "recovers the text our fine-tuned zone detectors shave off the block edges."),
    conf: float = typer.Option(0.25, help="Detector confidence threshold (manicule, yolo)."),
    yolo_weights: Optional[str] = typer.Option(
        None, "--yolo-weights",
        help="Local .pt for the YOLO detector — e.g. one fine-tuned on your own "
             "PAGE XML layout via scripts/train_zone_detector.py. Default: the "
             "off-the-shelf magistermilitum/YOLO_manuscripts weights."),
    manicule_weights: Optional[Path] = typer.Option(
        None, "--manicule-weights",
        help="Local Manicule .pt instead of the cached download (also $MOLE_MANICULE_WEIGHTS)."),
    sample: Optional[int] = typer.Option(None, help="Process only a random N pages (quick QC)."),
    qc: Path = typer.Option(Path("outputs/prep_qc.html"), help="QC contact-sheet HTML path."),
    write_crops: Optional[Path] = typer.Option(None, help="Also materialise cropped images into this folder (opt-in)."),
    from_zones: bool = typer.Option(False, "--from-zones", help="Rebuild QC (+crops) from existing zones.json — no detector, no GPU."),
    binarize: str = typer.Option(
        "none", help="Binarize images first: 'none', 'sauvola' (adaptive; for camera photos) or "
                     "'docres' (learned; cleaner on stained parchment, Sauvola kept where it "
                     "loses the ink; fetches 183 MB of weights on first use)."),
    binarize_out: Optional[Path] = typer.Option(None, help="Output dir for binarized images (default: <input_dir>-bin)."),
    sauvola_window: int = typer.Option(25, help="Sauvola local window in px (odd)."),
    sauvola_k: float = typer.Option(0.2, help="Sauvola k — higher = more aggressive/thinner ink."),
    stretch: bool = typer.Option(
        True, "--stretch/--no-stretch",
        help="Percentile-stretch grayscale before Sauvola (p2→20, p98→255). "
             "On by default; skipped on bitonal pages. When zones.json is present, "
             "percentiles are estimated inside the text zone so mounts do not set the range."),
    docres_min_ink: float = typer.Option(
        0.3, "--docres-min-ink",
        help="With --binarize docres: keep the Sauvola bitmap for pages where DocRes retains "
             "less than this share of Sauvola's ink (pale or stained pages). 0 = never."),
    docres_weights: Optional[Path] = typer.Option(
        None, "--docres-weights",
        help="Local docres.pkl instead of the cached download (also $MOLE_DOCRES_WEIGHTS)."),
    max_side: int = typer.Option(0, help="Downscale longest side to <= N px before binarizing (0 = off, never upsamples)."),
    normalize_scale: Optional[str] = typer.Option(
        None, "--normalize-scale",
        help="With --binarize, every page is resampled to a constant SCRIPT scale. How the "
             "script is measured: 'straight' (default: the ink-band height of the text lines, "
             "found by Manicule and straightened; Tim Raven's line body), 'none' (keep the "
             "original scale), 'lines' (nearly the same "
             "without a detector, in narrow strips), 'profile' (folded row profile; the old "
             "method, about 1.8 x larger numbers) or 'word' (word blobs; for ablation). Needed for "
             "cross-material retrieval: --max-side normalizes page size, not script size."),
    target_module: Optional[float] = typer.Option(
        None, "--target-module",
        help="Script module to normalize to, in px (default: 11.7 for 'straight', the encoder's "
             "training scale; otherwise, or with 0, this corpus's own median). Pass "
             "the value a codebook was fitted at to bring a new corpus into its space; "
             "`mole scale-target` prints it. NB pages may be UPSCALED past --max-side."),
    flatten: bool = typer.Option(
        True, "--flatten/--no-flatten",
        help="With --binarize, warp every page so that its text lines run level (on by "
             "default). Columns of pixels only move up or down; pages without usable lines "
             "stay as they are. Needs mole[detect]."),
    mask_background: bool = typer.Option(
        False, "--mask-background/--keep-background",
        help="With --binarize, keep only the writing on parchment: the mount of a fragment, "
             "its torn edges and holes, and the space between columns turn white. Uses SAM 2.1 "
             "(449 MB, fetched once; $MOLE_SAM_WEIGHTS for a local copy). Needs mole[detect]."),
) -> None:
    """Detect the main handwritten text zone of each page and store coordinates.

    Writes a zones.json manifest (reused by augview/train/embed) into the dataset
    folder; the detector runs once. Cropped images are opt-in via --write-crops.
    Use --from-zones to just re-view results from a stored manifest (fast, no GPU).

    With --binarize sauvola, instead binarizes the images (black-on-white) into a
    new folder + a QC sheet; combine with --sample N to preview before committing.
    --binarize docres uses DocRes on the same grey pages, keeping Sauvola where DocRes
    loses the ink; the choice per page lands in <out>/binarize.csv.
    Grayscale is percentile-stretched first (p2→20, p98→255; --no-stretch to skip).
    The script scale is equalised across pages too (--normalize-scale none to keep the
    original scale, e.g. for a model or codebook made at that scale); the per-page
    factors land in <out>/scale.json and in the QC sheet. And each page is flattened
    along its text lines (--no-flatten to skip); see <out>/flatten.csv. For fragments on a
    mount, add --mask-background.
    """
    if binarize != "none":
        from mole.prep.binarize import binarize_folder
        from mole.prep.scale import DEFAULT_LINE_BODY, DEFAULT_METHOD

        normalize_scale = normalize_scale or DEFAULT_METHOD
        if target_module is None and normalize_scale == "straight":
            target_module = DEFAULT_LINE_BODY

        out_dir = binarize_out or input_dir.parent / f"{input_dir.name}-bin"
        try:
            recs = binarize_folder(input_dir, out_dir, method=binarize, window=sauvola_window,
                                   k=sauvola_k, max_side=max_side or None, sample=sample,
                                   qc_html=qc, normalize_scale=normalize_scale,
                                   target_module=target_module or None, stretch=stretch,
                                   flatten=flatten, mask_background=mask_background,
                                   docres_min_ink=docres_min_ink, docres_weights=docres_weights)
        except ImportError as e:
            console.print(str(e), style="red", markup=False)
            raise typer.Exit(code=1)
        if sample is not None:
            console.print(f"[yellow]preview only ({len(recs)} images) — nothing written; "
                          f"tune --sauvola-window/--sauvola-k, then re-run without --sample[/yellow]")
        else:
            console.print(f"[green]✓ binarized {len(recs)} images → {out_dir}[/green]")
            if (out_dir / "labels.csv").is_file():
                console.print(f"[green]✓ labels.csv carried over (extensions → .png) → {out_dir}/labels.csv[/green]")
            if flatten:
                level = sum(1 for r in recs if "bend_before" in r)
                console.print(f"[green]✓ flattened {level} of {len(recs)} pages → "
                              f"{out_dir}/flatten.csv[/green]")
            if mask_background:
                done = sum(1 for r in recs if r.get("parchment"))
                console.print(f"[green]✓ background masked on {done} of {len(recs)} pages → "
                              f"{out_dir}/mask.csv[/green]")
            if normalize_scale != "none":
                console.print(f"[green]✓ scale factors → {out_dir}/scale.json[/green]")
            if binarize == "docres":
                kept = sum(1 for r in recs if r.get("binarizer") == "sauvola")
                console.print(f"[green]✓ DocRes on {len(recs) - kept} pages, Sauvola kept on "
                              f"{kept} → {out_dir}/binarize.csv[/green]")
        console.print(f"[green]✓ QC sheet → {qc}[/green]")
        return

    if normalize_scale not in (None, "none"):
        console.print("[red]--normalize-scale needs --binarize sauvola or docres: the module is measured "
                      "on the binarization and the resampled pages are what gets written.[/red]")
        raise typer.Exit(code=1)

    from mole.prep import prep_folder, qc_from_zones

    if from_zones:
        records = qc_from_zones(input_dir, zones_out=zones_out, qc_html=qc, write_crops=write_crops)
        console.print(f"[green]✓ rebuilt QC for {len(records)} pages from zones.json → {qc}[/green]")
        if write_crops:
            console.print(f"[green]✓ cropped images → {write_crops}[/green]")
        return

    try:
        det_kwargs = {}
        if yolo_weights and method == "manicule":
            method = "yolo"  # commands from before Manicule was the default
        if method == "manicule":
            det_kwargs["conf"] = conf
            if manicule_weights:
                det_kwargs["weights"] = manicule_weights
        if method == "yolo":
            det_kwargs["conf"] = conf
            if yolo_weights:
                det_kwargs["weights"] = yolo_weights
        manifest, records = prep_folder(input_dir, zones_out=zones_out, method=method,
                                        padding=padding, padding_frac=padding_frac,
                                        sample=sample, qc_html=qc,
                                        write_crops=write_crops, **det_kwargs)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    except ImportError as e:
        console.print(f"[red]Missing dependency for method '{method}': {e}[/red]")
        console.print("[yellow]For the Manicule and YOLO detectors: pip install 'mole[detect]'[/yellow]")
        raise typer.Exit(code=1)

    zpath = zones_out or (input_dir / "zones.json")
    n_fb = sum(1 for r in records if r.fell_back)
    console.print(f"[green]✓ {len(records)} pages → zones stored in {zpath}[/green]"
                  + (f" [yellow]({n_fb} fell back to whole page)[/yellow]" if n_fb else ""))
    if write_crops:
        console.print(f"[green]✓ cropped images → {write_crops}[/green]")
    console.print(f"[green]✓ QC sheet → {qc}[/green]")


# -------------------------------------------------------------------- scale-target
@app.command(name="scale-target")
def scale_target(
    datasets: list[Path] = typer.Argument(..., help="One or more dataset dirs to measure."),
    sample: int = typer.Option(200, help="Pages per dataset (deterministic, evenly spaced)."),
    method: str = typer.Option(
        "straight", help="straight (default) | lines | profile | word — see mole.prep.scale."),
    max_side: int = typer.Option(0, help="Cap the longest side first (match your prep run)."),
    write_codebook: Optional[Path] = typer.Option(
        None, "--write-codebook",
        help="Record the pooled target in an existing codebook provenance sidecar "
             "(<codebook>.npy.json), so `mole embed --codebook-from` applies it."),
) -> None:
    """Measure the script module (px) of one or more corpora.

    This is the instrument behind scale normalization, and it answers two
    questions. Before: how far apart are these corpora, and how uniform is each
    one internally (IQR/median)? After: did normalization actually collapse them
    onto one module? The pooled median — one vote per corpus — is the target to
    pass to `mole prep --target-module` or to pin into a codebook.
    """
    import json as _json

    from mole.prep.scale import corpus_target

    pooled, scans = corpus_target(datasets, sample=sample, method=method,
                                  max_side=max_side or None)
    from rich.table import Table

    table = Table(title=f"script module ({method})")
    for col in ("dataset", "median px", "IQR/median", "pages", "unmeasurable", "→ target ×"):
        table.add_column(col, justify="right" if col != "dataset" else "left")
    for s in scans:
        factor = f"{pooled / s.median:.2f}" if (pooled and s.median) else "—"
        table.add_row(Path(s.directory).name,
                      f"{s.median:.1f}" if s.median else "—",
                      f"{s.spread:.2f}" if s.spread is not None else "—",
                      str(s.n_measured), str(s.n_failed), factor)
    console.print(table)
    if not pooled:
        console.print("[red]nothing measurable — is this a folder of text pages?[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]pooled target: {pooled:.1f} px[/green]  "
                  f"(median of the per-corpus medians)")

    if write_codebook:
        prov = _json.loads(write_codebook.read_text(encoding="utf-8"))
        prov["script_module_target"] = round(float(pooled), 2)
        prov["scale_method"] = method
        write_codebook.write_text(_json.dumps(prov, indent=2), encoding="utf-8")
        console.print(f"[green]✓ pinned script_module_target={pooled:.1f} → {write_codebook}"
                      f"[/green]\n  `mole embed --codebook-from` will now normalize to it.")


# ------------------------------------------------------------------------ augview
@app.command()
def augview(
    folder: Path = typer.Argument(..., help="Folder of images to sample from."),
    output: Path = typer.Option(Path("outputs/augview.html"), help="Output HTML grid."),
    n_images: int = typer.Option(5, help="Number of source images."),
    n_views: int = typer.Option(5, help="Augmented views per image."),
    preset: Optional[AugPreset] = typer.Option(
        None, help="Preview one preset only (default: all three side by side)."),
    window_size: int = typer.Option(512, help="Patch-window size sampled before augmenting."),
    zones: Optional[Path] = typer.Option(None, help="zones.json to restrict sampling (default: auto-discover in folder)."),
    no_zones: bool = typer.Option(False, "--no-zones", help="Ignore any zones.json; sample the whole page."),
    seed: int = typer.Option(0, help="Random seed for reproducible grids."),
) -> None:
    """Preview augmentation strength as an image grid (CPU-only, seconds).

    Restricts sampling to the prep text zone when a zones.json is found in the
    folder (or given via --zones), so windows never come from background/clutter.
    """
    from mole.data.augment import augview as _augview

    presets = [preset] if preset is not None else None
    out = _augview(str(folder), str(output), n_images=n_images, n_views=n_views,
                   presets=presets, seed=seed, window_size=window_size,
                   zones_path=str(zones) if zones else None, use_zones=not no_zones)
    console.print(f"[green]✓ wrote augmentation grid → {out}[/green]")


# -------------------------------------------------------------------------- train
@app.command()
def train(
    config: Path = typer.Argument(..., help="YAML config file."),
    output_dir: Optional[Path] = typer.Option(None, help="Run directory (overrides config)."),
    mode: str = typer.Option("scratch", help="'scratch' or 'continual' (replay: Phase 7)."),
    resume: Optional[Path] = typer.Option(None, help="Resume from a checkpoint (auto if run dir has one)."),
    init_from: Optional[Path] = typer.Option(
        None, "--init-from",
        help="Warm-start weights from a foreign (original AttMask/iBOT) or mole checkpoint "
             "(fresh run at step 0; ignored when resuming)."),
    set_: list[str] = typer.Option([], "--set", help="Override a config leaf, e.g. optim.lr=1e-4."),
) -> None:
    """Pretrain (or continually update) the base model with AttMask."""
    from mole.selfsup.train import train as _train

    _train(config, output_dir=output_dir, mode=mode, resume=resume, overrides=list(set_),
           init_from=init_from)


# ----------------------------------------------------------------------- finetune
@app.command()
def finetune(
    config: Path = typer.Argument(..., help="YAML config file."),
    base_checkpoint: Path = typer.Argument(..., help="Base checkpoint to branch from."),
    output_dir: Optional[Path] = typer.Option(None, help="Run directory (a new branch)."),
    set_: list[str] = typer.Option([], "--set", help="Override a config leaf."),
) -> None:
    """Branch a dataset-specific finetune from a base checkpoint (never mutates base)."""
    _todo("finetune", phase=7)


# -------------------------------------------------------------------------- embed
@app.command()
def embed(
    checkpoint: Path = typer.Argument(..., help="Model checkpoint to extract with."),
    input_dir: Path = typer.Argument(..., help="Folder of images to embed."),
    output: Path = typer.Argument(..., help="Output .npy/.parquet path."),
    pooling: Pooling = typer.Option(
        Pooling.VLAD,
        help="Page pooling. vlad (default, strongest, 38400-d + needs a codebook); "
             "mean / meanstd (codebook-free, 384/768-d, incremental); cov (codebook-free "
             "second-order/bilinear, ~74k-d, reduce with --whiten-dim); cls; patches (raw)."),
    whiten: bool = typer.Option(False, help="Apply PCA-whitening (fixed-vector poolings)."),
    whiten_dim: Optional[int] = typer.Option(
        None, "--whiten-dim",
        help="PCA-whiten AND reduce to this many dims (implies --whiten; e.g. 384 for the "
             "writer-retrieval VLAD->384 recipe)."),
    batch_size: int = typer.Option(32, help="Windows per forward pass."),
    vlad_clusters: int = typer.Option(
        100, help="VLAD codebook size (pooling=vlad). Default 100 = Raven's C."),
    seed: int = typer.Option(0, help="VLAD k-means seed (reproducible codebook)."),
    device: Optional[str] = typer.Option(None, help="Force device (cuda/mps/cpu); default auto."),
    foreground: bool = typer.Option(
        True, "--foreground/--no-foreground",
        help="Drop background patch tokens before patches/vlad pooling (default on; "
             "no-op for mean/cls)."),
    foreground_method: str = typer.Option(
        "contrast", help="Foreground test. 'raven' = the rule in Raven, Matei & Fink (ICDAR 2024): "
                          ">= t_fg 10px of foreground per patch, polarity auto-detected. "
                          "'intensity' = legacy rule from attmask/extract_embeddings.py (mean < 1-thr; "
                          "assumes black-ink-on-white; that script is likely not Raven et al.'s code). "
                          "'contrast' = local std (polarity-invariant; the one that works on "
                          "parchment/colour). Empirically the choice barely matters."),
    foreground_threshold: Optional[float] = typer.Option(
        None, help="Per-PATCH keep threshold; defaults: raven = t_fg 10px (10/256 = 3.9% of a "
                   "16x16 patch, the paper's value), contrast = 0.05 (std>thr), intensity = 0.02."),
    window_foreground: bool = typer.Option(
        False, "--window-foreground/--no-window-foreground",
        help="Raven's inference WINDOW pre-filter: skip windows below "
             "--window-foreground-threshold foreground BEFORE the ViT (parity + saves compute)."),
    window_foreground_threshold: float = typer.Option(
        0.025, help="Per-WINDOW keep threshold (paper: >2.5% foreground pixels). Distinct from "
                    "the per-patch t_fg above."),
    vlad_intra_norm: bool = typer.Option(
        False, "--vlad-intra-norm/--no-vlad-intra-norm",
        help="Per-cluster intra-normalisation in VLAD (All About VLAD, CVPR 2013): a "
             "burstiness fix. Default OFF (Raven's plain VLAD). Turn it ON for SKEWED "
             "collections with a dominant hand (measured +0.09..+0.13 macro on Flanders, "
             "+0.06 Utrecht) — but it mildly HURTS balanced ones (e.g. Leroy), so it is "
             "opt-in, not the default. See the recipe in VLAD_ADAPTATION_RESULTS.md / "
             "WORKFLOW.md. All embeddings in one index must agree on this flag."),
    kmeans_batch_size: int = typer.Option(
        10_000, "--kmeans-batch-size",
        help="MiniBatchKMeans batch for the VLAD codebook fit. mole's default 10,000 is a "
             "real minibatch fit; Raven's released code uses 1,000,000 with n_init 1 — on a "
             "pool of that size it is effectively full-batch Lloyd and gives different "
             "centres. Use --kmeans-batch-size 1000000 --kmeans-n-init 1 for parity runs "
             "(needs RAM for one batch: 1e6 x 384 float64 = 3 GB)."),
    kmeans_n_init: int = typer.Option(
        3, "--kmeans-n-init", help="MiniBatchKMeans restarts (best inertia kept). Raven: 1."),
    vlad_pooling: str = typer.Option(
        "sum", "--vlad-pooling",
        help="How each cluster's residuals are pooled: 'sum' (plain VLAD, the paper) or "
             "'gmp' (generalized max pooling, Murray & Perronnin 2014: a ridge solve that "
             "gives every descriptor equal say, so a burst of near-identical patches can't "
             "dominate a cluster block). Raven's VLAD class defaults to gmp — unpublished; "
             "his released inference script uses sum. Independent of the codebook, so "
             "--codebook-from works with either; a PCA/whitening must be refit per "
             "pooling. All embeddings in one index must agree on this."),
    gmp_gamma: float = typer.Option(
        1000.0, "--gmp-gamma",
        help="Ridge regularisation for --vlad-pooling gmp (Raven's default 1000). Larger = "
             "closer to plain sum; smaller = more aggressive equalisation."),
    invert: Optional[bool] = typer.Option(
        None, "--invert/--no-invert",
        help="Negate intensity at load (white-on-black -> black-on-white). Default: inherit "
             "the training value from the checkpoint."),
    codebook_from: Optional[Path] = typer.Option(
        None, "--codebook-from",
        help="Reuse a saved .codebook.npy (pooling=vlad) instead of fitting one on this set — "
             "e.g. a codebook fit on the training split (fit-on-train / apply-on-test)."),
    whiten_from: Optional[Path] = typer.Option(
        None, "--whiten-from",
        help="Apply a saved .whiten.npz PCA-whitening transform (fit on another split) instead "
             "of fitting it transductively — Raven's fit-on-train / apply-on-test protocol. A "
             "transductive --whiten-dim run saves its transform as <out>.whiten.npz for reuse."),
    vlad_max_descriptors: int = typer.Option(
        0, help="Cap descriptors used to FIT the VLAD codebook. Default 0 = use ALL, as in Raven "
                "('gather all foreground tokens from the entire training set'). Set a positive N "
                "to subsample for tractability — a deviation from the paper."),
    head: Optional[Path] = typer.Option(
        None, "--head",
        help="Apply a trained Tier-1 head.pt (linear v0): projects foreground patch tokens "
             "into the learned space before pooling. Must match the checkpoint it was trained on."),
    scale_normalize: Optional[bool] = typer.Option(
        None, "--scale-normalize/--no-scale-normalize",
        help="Resample each page to a constant script module before tiling. Default: on "
             "when a target is available (--target-module, or one recorded by the "
             "--codebook-from provenance), off otherwise. Pages already normalized by "
             "`mole prep` are recognised via scale.json and not touched again."),
    target_module: float = typer.Option(
        0.0, "--target-module", help="Script module in px to normalize to (overrides the "
                                     "codebook's). `mole scale-target` prints it."),
    scale_method: Optional[str] = typer.Option(
        None, help="Script-size measure: straight | lines | profile | word (default: the one the "
                   "inherited target was measured with, else straight)."),
    set_: list[str] = typer.Option([], "--set", help="Override embed geometry, e.g. window_size=384."),
) -> None:
    """Extract page embeddings (mean/cls/vlad/patches) with lineage stamping.

    The Raven-parity VLAD baseline is now the DEFAULT (vlad pooling, C=100,
    foreground on via the polarity-invariant contrast test, plain VLAD without
    intra-normalisation, codebook fit on all tokens), so a retrieval embed is just:

        mole embed CKPT DATASET out.npy            # add --invert for black-on-white input

    Geometry: window_size / use_zones / invert inherit from the checkpoint;
    overlap defaults to 0 (non-overlapping inference tiles — much faster than
    the dense training grid). Override any of it with --set key=value
    (e.g. --set overlap=0.5 to match training).
    """
    from mole.embed import embed as _embed

    _embed(checkpoint, input_dir, output, pooling=pooling, whiten=whiten, head=head,
           overrides=list(set_), batch_size=batch_size, vlad_clusters=vlad_clusters,
           vlad_max_descriptors=vlad_max_descriptors,
           kmeans_batch_size=kmeans_batch_size, kmeans_n_init=kmeans_n_init,
           seed=seed, device=device, foreground=foreground,
           foreground_threshold=foreground_threshold, foreground_method=foreground_method,
           window_foreground=window_foreground,
           window_foreground_threshold=window_foreground_threshold,
           vlad_intra_norm=vlad_intra_norm, vlad_pooling=vlad_pooling,
           gmp_gamma=gmp_gamma,
           invert=invert, codebook_from=codebook_from, whiten_dim=whiten_dim,
           whiten_from=whiten_from, scale_normalize=scale_normalize,
           target_module=target_module or None, scale_method=scale_method)


# ----------------------------------------------------------------------- codebook
@app.command()
def codebook(
    checkpoint: Path = typer.Argument(..., help="Model checkpoint the descriptors come from."),
    datasets: list[Path] = typer.Argument(..., help="One or more dataset dirs to pool over."),
    out: Path = typer.Option(..., "--out", help="Codebook path (.npy); provenance → <out>.json."),
    clusters: int = typer.Option(100, "--clusters", help="VLAD codebook size K."),
    max_descriptors: int = typer.Option(
        4_000_000, "--max-descriptors",
        help="Reservoir capacity: caps PEAK RAM (K*dim*4 bytes) regardless of corpus size."),
    batch_size: int = typer.Option(32, help="Windows per forward pass."),
    seed: int = typer.Option(0, help="Seed for the reservoir sample and k-means."),
    device: Optional[str] = typer.Option(None, help="cuda | mps | cpu (default: auto)."),
    head: Optional[Path] = typer.Option(None, "--head", help="Apply a trained Tier-1 head first."),
    foreground: bool = typer.Option(True, "--foreground/--no-foreground",
                                    help="Keep only foreground patch tokens."),
    foreground_threshold: Optional[float] = typer.Option(None, help="Override the fg threshold."),
    foreground_method: str = typer.Option("contrast", help="contrast | intensity | raven."),
    window_foreground: bool = typer.Option(False, "--window-foreground/--no-window-foreground",
                                           help="Drop near-blank windows before the ViT."),
    window_foreground_threshold: float = typer.Option(0.025, help="Window foreground floor."),
    invert: Optional[bool] = typer.Option(None, "--invert/--no-invert",
                                          help="Override the checkpoint's polarity."),
    scale_target: Optional[str] = typer.Option(
        None, "--scale-target",
        help="Pin the SCRIPT SCALE this vocabulary is defined at: 'auto' (measure this "
             "corpus's median module and record it — nothing is resampled) or a number in "
             "px (resample the fit pages to it first). Either way `mole embed "
             "--codebook-from` then normalizes every corpus to that module. Default: off."),
    scale_method: Optional[str] = typer.Option(
        None, help="Script-size measure: straight | lines | profile | word (default: the one the "
                   "inherited target was measured with, else straight)."),
    adapt_from: Optional[Path] = typer.Option(
        None, "--adapt-from",
        help="VOCABULARY ADAPTATION (All About VLAD, CVPR 2013): instead of clustering, "
             "load this frozen codebook and move each centre to the mean of DATASETS' "
             "descriptors in its cell. K and script scale are inherited from it. Cheap "
             "middle ground between a frozen codebook and a full transductive refit."),
    adapt_min_assigned: int = typer.Option(
        50, "--adapt-min-assigned",
        help="With --adapt-from: cells collecting fewer target descriptors keep their "
             "frozen centre (a noisy mean would hurt)."),
    kmeans_batch_size: int = typer.Option(
        10_000, "--kmeans-batch-size",
        help="MiniBatchKMeans batch (Raven's released code: 1000000 with --kmeans-n-init 1)."),
    kmeans_n_init: int = typer.Option(3, "--kmeans-n-init", help="k-means restarts (Raven: 1)."),
    set_: Optional[list[str]] = typer.Option(
        None, "--set", help="Geometry overrides, e.g. --set window_size=224 --set overlap=0.5."),
) -> None:
    """Fit ONE VLAD codebook over several datasets, in bounded memory.

    The index primitive: fit once over a pooled corpus, freeze, then encode every
    archive with `mole embed --codebook-from <out>` so all archives share one
    comparable space. Descriptors are streamed into a reservoir, so peak RAM is set
    by --max-descriptors, not by corpus size. Same geometry defaults as ``mole embed``
    (overlap=0 unless overridden).

    --scale-target additionally couples the vocabulary to a script scale, so a
    corpus imaged at another magnification is brought to it before being encoded.
    """
    from mole.embed import fit_corpus_codebook

    prov = fit_corpus_codebook(
        checkpoint, datasets, out, clusters=clusters, max_descriptors=max_descriptors,
        overrides=set_, batch_size=batch_size, seed=seed, device=device, head=head,
        foreground=foreground, foreground_threshold=foreground_threshold,
        foreground_method=foreground_method, window_foreground=window_foreground,
        window_foreground_threshold=window_foreground_threshold, invert=invert,
        scale_target=scale_target, scale_method=scale_method,
        adapt_from=adapt_from, adapt_min_assigned=adapt_min_assigned,
        kmeans_batch_size=kmeans_batch_size, kmeans_n_init=kmeans_n_init)
    verb = "adapted" if prov.get("adapted_from") else "fitted"
    console.print(
        f"[green]✓ {prov['clusters']}-cluster codebook ({verb}) → {out}[/green]\n"
        f"  sampled {prov['descriptors_sampled']:,} of {prov['descriptors_seen']:,} descriptors "
        f"from {prov['n_pages']} pages / {len(prov['datasets'])} dataset(s)\n"
        f"  provenance → {out}.json")
    if prov.get("adapted_from"):
        console.print(f"  adapted from {prov['adapted_from']} — moved "
                      f"{prov['adapted_centres']}/{prov['clusters']} centres "
                      f"({prov['kept_frozen_centres']} kept frozen)")
    if prov.get("script_module_target"):
        console.print(f"  script module pinned at {prov['script_module_target']}px "
                      f"— embeds against this codebook normalize to it")


# ------------------------------------------------------------------- codebook-viz
@app.command(name="codebook-viz")
def codebook_viz(
    embeddings: Path = typer.Argument(
        ..., help="A vlad embeddings .npy; reads its .codebook.npy + .mapping.json sidecar."),
    checkpoint: Optional[Path] = typer.Option(
        None, help="Model checkpoint (default: the one recorded in the sidecar)."),
    out: Optional[Path] = typer.Option(
        None, help="Output HTML (default: <embeddings>.codebook.viz.html)."),
    per_word: int = typer.Option(24, "--per-word", help="Nearest patches to show per word."),
    max_pages: int = typer.Option(
        250, "--max-pages", help="Pages to sample for descriptors (0 = all; more = slower)."),
    mosaic_windows: int = typer.Option(
        6, "--mosaics", help="How many per-window assignment mosaics to render."),
    method: str = typer.Option("umap", help="Centroid projection: umap | pca | tsne."),
    theme: str = typer.Option("light", help="Initial theme: light (publication) | dark."),
    device: Optional[str] = typer.Option(None, help="Force device (cuda/mps/cpu); default auto."),
    seed: int = typer.Option(0, help="Projection/sampling seed."),
) -> None:
    """Visualise what a VLAD codebook learned: nearest-patch montages, per-window
    assignment mosaics, an occupancy histogram, and the centroid geometry."""
    from mole.viz.codebook import visualize_codebook

    path = visualize_codebook(
        embeddings, checkpoint=checkpoint, out=out, per_word=per_word,
        max_pages=max_pages, mosaic_windows=mosaic_windows, method=method,
        theme=theme, seed=seed, device=device)
    console.print(f"[green]✓ codebook report → {path}[/green]")


# ---------------------------------------------------------------------------- viz
@app.command()
def viz(
    embeddings: Path = typer.Argument(..., help="Embeddings .npy (its .mapping.json sidecar is read too)."),
    out: Optional[Path] = typer.Option(None, help="Output HTML (default: <embeddings>.viz.html)."),
    method: str = typer.Option("auto", help="2D projection: auto (PCA→UMAP) | pca | tsne | umap."),
    pca_whiten: bool = typer.Option(
        False, "--pca-whiten/--no-pca-whiten",
        help="Whiten PCA scores before UMAP. Default OFF: UMAP already handles scale, "
             "and whitening amplifies noisy low-variance dims → fuzzier maps (cf. the "
             "Antwerp whitening finding). Pass --pca-whiten for the old Sluis recipe."),
    pca_dim: int = typer.Option(
        150, "--pca-dim",
        help="PCA dimensions before UMAP/t-SNE. Capped at N-1 (and D). Default 150."),
    umap_neighbors: int = typer.Option(
        15, "--umap-neighbors", help="UMAP n_neighbors (local vs global structure)."),
    umap_min_dist: float = typer.Option(
        0.1, "--umap-min-dist", help="UMAP min_dist (lower = tighter clusters)."),
    clusters: Optional[Path] = typer.Option(
        None, "--clusters",
        help="A `mole cluster` report (.clusters.json): adds a switchable colour scheme per FINCH level."),
    highlight: Optional[list[str]] = typer.Option(
        None, "--highlight",
        help="Filename stem(s) to ring-highlight (repeatable). Generalises Sluis target docs."),
    highlight_file: Optional[Path] = typer.Option(
        None, "--highlight-file",
        help="Text file of stems/filenames to ring-highlight, one per line (# comments ok)."),
    highlight_labels: bool = typer.Option(
        True, "--highlight-labels/--no-highlight-labels",
        help="Print the name next to each ring-highlighted charter (default). "
             "--no-highlight-labels keeps only the red ring — for many targets "
             "with long names, where the labels would drown the map."),
    point_size: float = typer.Option(
        9.0, "--point-size", help="Initial map marker size in px (slider in the page)."),
    theme: str = typer.Option(
        "dark", help="Initial theme: dark (Cursor-style) | light (publication). Toggle in the page."),
    show_labels: bool = typer.Option(
        False, "--labels/--no-labels",
        help="Start with the active category id printed inside each point."),
    neighbor_lines: bool = typer.Option(
        False, "--neighbor-lines/--no-neighbor-lines",
        help="Start with connector lines from a selected charter to its nearest "
             "neighbours switched on. Off by default (a 'neighbour lines' toggle in "
             "the page switches them on); the thumbnails under the viewer show the "
             "same neighbours either way."),
    images: bool = typer.Option(
        True, "--images/--no-images",
        help="Embed charter images so any point opens in the viewer (bipanel)."),
    max_mb: float = typer.Option(
        0.0, "--max-mb", help="Cap the file size (MB); 0 = no cap (local use)."),
    map_backend: str = typer.Option(
        "auto", "--map",
        help="Map backend: bokeh (zoom/pan viewer bipanel; default when installed) | svg | auto."),
    seed: int = typer.Option(0, help="Projection seed (reproducible)."),
) -> None:
    """Interactive 2D map of an embeddings file — map + charter viewer bipanel.

    Separate from ``mole review``: this file has no suggestion lists and never
    writes decisions. Colour by hand/dataset/FINCH level with the in-page picker;
    ring target documents with --highlight / --highlight-file.
    """
    from mole.review.render import render_review

    out = out or embeddings.with_suffix(".viz.html")
    path, summary = render_review(
        embeddings, out=out, clusters=clusters, method=method, seed=seed,
        map_backend=map_backend, mode="viz", images=images, image_scope="all",
        max_mb=max_mb, highlight=highlight, highlight_file=highlight_file,
        point_size=point_size, pca_whiten=pca_whiten, pca_dim=pca_dim,
        umap_neighbors=umap_neighbors,
        umap_min_dist=umap_min_dist, theme=theme, show_labels=show_labels,
        highlight_labels=highlight_labels, neighbor_lines=neighbor_lines)
    console.print(f"[green]✓ viz → {path}[/green]\n  {summary}")


# ------------------------------------------------------------------------ cluster
@app.command()
def cluster(
    embeddings: Path = typer.Argument(..., help="Embeddings .npy (its .mapping.json is read too)."),
    metric: str = typer.Option("cosine", help="Neighbour metric: cosine | euclidean."),
    out: Optional[Path] = typer.Option(None, help="Report path (default: <embeddings>.clusters.json)."),
) -> None:
    """Cluster documents with FINCH — parameter-free, no K to choose.

    Returns a hierarchy of partitions (fine → coarse) and, where a labels.csv exists,
    scores each level against that partial ground truth (purity / NMI / ARI over
    labeled documents only). Feed the report to `mole viz --clusters` to flip between
    discovered clusters and known hands on the same projection.
    """
    from mole.cluster.run import cluster_embeddings, format_report

    report = cluster_embeddings(embeddings, out=out, metric=metric)
    console.print(format_report(report))
    console.print(f"[green]✓ report → {report['_path']}[/green]")


# --------------------------------------------------------------------------- eval
@app.command()
def eval(  # noqa: A001 - deliberately mirrors the subcommand name
    embeddings: Path = typer.Argument(..., help="Embeddings .npy to evaluate (page-level)."),
    datasets_root: Path = typer.Argument(..., help="Dataset dir or root holding labels.csv."),
    metric: str = typer.Option("cosine", help="Ranking metric: cosine | euclidean."),
    topk: str = typer.Option("1,5,10", help="Comma-separated Top-k cutoffs to report."),
    min_confidence: Optional[float] = typer.Option(
        None, "--min-confidence",
        help="Drop labels whose confidence column is below this floor (e.g. Leroy auto-matches)."),
    cross_doc_only: bool = typer.Option(
        False, "--cross-doc-only",
        help="Relevance = same hand AND different charter (excludes sibling scans)."),
    holdout_hands: Optional[Path] = typer.Option(
        None, "--holdout-hands",
        help="Split file (JSON) of held-out hands; restricts queries to them (gallery stays full)."),
    per_hand: bool = typer.Option(
        False, "--per-hand", help="Print the worst-first per-hand AP table."),
    rerank: Optional[str] = typer.Option(
        None, "--rerank",
        help="Post-hoc retrieval stage over the descriptors: 'sgr' (similarity-graph "
             "reranking, Peer et al. ICDAR 2023). Reads the .npy as-is and changes "
             "nothing on disk. NB this is a GALLERY-dependent trick, not an embedding "
             "improvement — report it beside the plain number, not instead of it."),
    rerank_k: int = typer.Option(2, "--rerank-k", help="Neighbours aggregated (sgr)."),
    rerank_layers: int = typer.Option(1, "--rerank-layers", help="Propagation rounds (sgr)."),
    rerank_gamma: float = typer.Option(
        0.1, "--rerank-gamma",
        help="Edge-weight decay (sgr). Lower = trust only close neighbours. Default "
             "0.1, not the paper's 0.4: the useful value tracks the archive's Top-1, "
             "and on a low-precision gallery reranking can hurt. Tune per archive."),
    out: Optional[Path] = typer.Option(None, help="JSON report path (default: <embeddings>.eval.json)."),
) -> None:
    """Retrieval benchmark from partial labels: mAP, Top-k, cross-dataset breakdown."""
    from mole.eval import evaluate, format_report, load_hand_set

    ks = tuple(int(k) for k in topk.split(",") if k.strip())
    hold = load_hand_set(holdout_hands) if holdout_hands else None
    result = evaluate(embeddings, datasets_root, metric=metric, topk=ks,
                      min_confidence=min_confidence, cross_doc_only=cross_doc_only,
                      holdout_hands=hold, rerank=rerank, rerank_k=rerank_k,
                      rerank_layers=rerank_layers, rerank_gamma=rerank_gamma, out=out)
    console.print(format_report(result, per_hand=per_hand))


@app.command(name="eval-compare")
def eval_compare(
    evals: list[Path] = typer.Argument(
        ..., help="eval.json files in BASELINE CANDIDATE pairs: A B  [A2 B2 ...]. "
                  "One pair = the paired per-hand report; several = the §4.2 "
                  "multi-archive decision rule."),
    section: str = typer.Option("overall", help="Which block to compare: overall | within_dataset | cross_dataset."),
    n_boot: int = typer.Option(10000, help="Hand-level bootstrap resamples for the CI."),
    seed: int = typer.Option(0, help="Bootstrap seed (reproducible CI)."),
) -> None:
    """Paired per-hand ΔAP between eval.json files: bootstrap CI + sign test.

    With one A/B pair this is the single-archive report. With several pairs it
    applies the SUPERVISED_PLAN.md §4.2 rule instead: each archive is compared on
    its OWN gallery, the headline is the mean of the per-archive Δmacro (so a
    90-hand archive cannot outvote a 3-hand one), the CI resamples hands within
    each archive, and the guardrail flags any archive below -0.01.
    """
    from mole.eval import (
        compare_evals, compare_evals_multi, format_compare, format_multi_compare)

    if len(evals) < 2 or len(evals) % 2:
        raise typer.BadParameter(
            f"expected eval.json files in BASELINE CANDIDATE pairs, got {len(evals)}")
    pairs = list(zip(evals[::2], evals[1::2]))
    if len(pairs) == 1:
        console.print(format_compare(
            compare_evals(*pairs[0], section=section, n_boot=n_boot, seed=seed)))
    else:
        console.print(format_multi_compare(compare_evals_multi(
            pairs, section=section, n_boot=n_boot, seed=seed)))


# ------------------------------------------------------------------------ review
@app.command()
def review(
    embeddings: Path = typer.Argument(..., help="Embeddings .npy (its .mapping.json is read too)."),
    out: Optional[Path] = typer.Option(None, help="Output HTML (default: <embeddings>.review.html)."),
    clusters: Optional[Path] = typer.Option(
        None, "--clusters", help="A `mole cluster` report, for the 'possible new hand' list."),
    limit: int = typer.Option(25, help="Suggestions per list (drives the file size)."),
    max_mb: float = typer.Option(
        10.0, "--max-mb", help="Cap the finished file so it survives an email attachment "
                               "limit; 0 = no cap. Images are added most-important-first "
                               "until it is reached."),
    image_cache: Optional[Path] = typer.Option(
        None, "--image-cache", help="Reuse encoded pages between builds. A BUILD-TIME "
                                    "artifact only — it never travels with the report."),
    image_url: Optional[str] = typer.Option(
        None, "--image-url", help="Link template for the full-resolution scan, e.g. "
                                  "'https://archive.example/{filename}'. Defaults to local "
                                  "file:// links."),
    images: bool = typer.Option(True, "--images/--no-images", help="Embed the charter images."),
    image_scope: str = typer.Option(
        "listed", "--image-scope",
        help="Which charters get an embedded page: 'listed' (only those appearing in "
             "a suggestion, the emailable default) or 'all' (every document, so any "
             "point on the map can be clicked — pair with --max-mb 0 for local use)."),
    cluster_method: str = typer.Option(
        "both", "--cluster-method",
        help="Discovered-cluster colour schemes: 'finch' (parameter-free hierarchy) "
             "| 'hdbscan' (density-based, marks unclusterable charters as noise and "
             "copes better with very uneven hand sizes) | 'both'."),
    map_backend: str = typer.Option(
        "auto", "--map",
        help="Map backend: 'bokeh' (dark, zoom/pan/box-zoom tools, and the same "
             "toolbar on the charter viewer) | 'svg' (lean, ~4 MB smaller) | 'auto' "
             "(bokeh when installed)."),
    method: str = typer.Option("auto", help="2D projection: auto | pca | tsne | umap."),
    seed: int = typer.Option(0, help="Projection and split seed."),
    false_positives: bool = typer.Option(
        True, "--false-positives/--no-false-positives",
        help="Build the false-positive tab (recorded pages that may be "
             "misidentified). --no-false-positives drops it: in these archives a "
             "recorded identification is rarely wrong."),
) -> None:
    """Build a case-by-case hand-review sheet for a partially labeled archive.

    Three tabs — false positives (a recorded charter against its hand), false
    negatives (an unattributed charter against the known hand it sits with) and
    new hands (an unlabeled cluster from the FINCH cut that best recovers the
    recorded scribes, shown as a grid of pages with a checkbox each: untick the
    pages that do not belong, deselect all to reject the hand). Cosine
    distances stay on screen. Decisions are Keep / Reject / Not sure and leave
    as a CSV; labels.csv is never written. There is no map in this file (use
    ``mole viz`` for that).
    """
    from mole.review.render import render_review

    path, summary = render_review(
        embeddings, out=out, clusters=clusters, limit=limit, max_mb=max_mb,
        image_cache=image_cache, image_url=image_url, images=images,
        image_scope=image_scope, map_backend=map_backend, mode="review",
        cluster_method=cluster_method, method=method, seed=seed,
        false_positives=false_positives)
    console.print(f"[green]✓ review sheet → {path}[/green]\n  {summary}")


# -------------------------------------------------------------------- cross
@app.command()
def cross(
    embeddings: list[Path] = typer.Argument(
        ..., help="One pooled embeddings .npy (several dataset folders embedded together), "
                  "or several .npy files from the SAME checkpoint and codebook to stack."),
    out: Optional[Path] = typer.Option(None, help="Output HTML (default: <first>.cross.html; "
                                                  "the JSON report lands beside it)."),
    limit: int = typer.Option(
        12, help="Candidates per list PER ARCHIVE PAIR (every pair of archives keeps its "
                 "own top N; the sheet has a pair selector)."),
    center: bool = typer.Option(
        True, "--center/--no-center",
        help="Subtract each archive's mean vector before comparing (default on: removes "
             "the shared 'how this repository scans' component). --no-center to see "
             "the raw space."),
    min_confidence: Optional[float] = typer.Option(
        None, "--min-confidence",
        help="Treat labels whose confidence column is below this as unlabeled "
             "(e.g. Leroy auto-matches)."),
    max_mb: float = typer.Option(
        0.0, "--max-mb", help="Cap the finished file (MB); 0 = no cap (local use)."),
    image_cache: Optional[Path] = typer.Option(
        None, "--image-cache", help="Reuse encoded pages between builds (build-time only)."),
    image_url: Optional[str] = typer.Option(
        None, "--image-url", help="Link template for the original scan, e.g. "
                                  "'https://archive.example/{filename}'."),
    images: bool = typer.Option(True, "--images/--no-images", help="Embed the page images."),
    seed: int = typer.Option(0, help="Seed for the reference subsample."),
) -> None:
    """Cross-archive hand candidates: which scribes appear in more than one collection?

    Needs pages from ≥2 dataset folders in ONE embedding space (one checkpoint,
    one codebook, one intra-norm setting). Measures how much the space still
    ranks archives rather than hands (neighbour purity vs chance), centers each
    archive, then lists mutual cross-archive page pairs (CSLS), pages that sit
    with a hand of another archive, and cross-archive hand pairs — every score
    beside the within-archive same-hand / different-hand reference. There is
    no ground truth here; the sheet asks, the reviewer decides, decisions leave
    as a CSV. labels.csv is never written.
    """
    from mole.review.render import render_cross

    path, summary = render_cross(
        embeddings, out=out, limit=limit, max_mb=max_mb, image_cache=image_cache,
        image_url=image_url, images=images, center=center,
        min_confidence=min_confidence, seed=seed)
    console.print(f"[green]✓ cross-archive sheet → {path}[/green]\n  {summary}")


# -------------------------------------------------------------------- xvlad
@xvlad_app.command("train")
def xvlad_train(
    data: list[str] = typer.Argument(
        ..., help="Labelled folders: FOLDER, FOLDER=labels.csv or NAME:FOLDER=labels.csv."),
    out: Path = typer.Option(..., "--out", help="Checkpoint to write (.pt)."),
    kind: str = typer.Option(
        "resnet18", help="resnet18 (the paper's encoder) | tokens (mole variant: only the "
                         "aggregator is trained, on a frozen ViT's patch tokens)."),
    pretrained: Optional[Path] = typer.Option(
        None, help="ImageNet ResNet-18 state dict (kind=resnet18)."),
    backbone: Optional[Path] = typer.Option(
        None, help="Frozen ViT checkpoint (kind=tokens)."),
    module: float = typer.Option(
        20.0, help="Script line-body height pages are resampled to, so a 32 px patch spans "
                   "the same amount of writing everywhere. 0 = native resolution."),
    steps: int = typer.Option(3000, help="Optimizer steps."),
    writers_per_batch: int = typer.Option(4, help="Writers per batch (4 samples each)."),
    set_size: int = typer.Option(64, help="Patches or tokens per sample."),
    lr: float = typer.Option(5e-4, help="Peak learning rate."),
    per_page: int = typer.Option(512, help="Patches or tokens kept per training page."),
    intra_norm: str = typer.Option(
        "global", help="global (the authors' released code) | head (the paper's text)."),
    workers: int = typer.Option(4, help="CPU processes for patch extraction."),
    seed: int = typer.Option(0, help="Seed (also picks the validation writers)."),
    device: Optional[str] = typer.Option(None, help="cuda | mps | cpu (default: auto)."),
) -> None:
    """Train an X-VLAD model from labels.csv files (>= 2 pages per writer)."""
    from mole.xvlad.run import train
    from mole.xvlad.train import TrainConfig

    cfg = TrainConfig(steps=steps, writers_per_batch=writers_per_batch, set_size=set_size,
                      lr=lr, warmup=max(1, steps // 10), val_every=max(1, steps // 12),
                      seed=seed)
    train(data, out, kind=kind, pretrained=pretrained, backbone=backbone,
          module=module or None, per_page=per_page, intra_norm=intra_norm, cfg=cfg,
          device=device, workers=workers, log=console.print)


@xvlad_app.command("embed")
def xvlad_embed(
    checkpoint: Path = typer.Argument(..., help="Checkpoint from `mole xvlad train`."),
    input_dir: Path = typer.Argument(..., help="Folder of binarised page images."),
    output: Path = typer.Argument(..., help="Output .npy (sidecar written beside it)."),
    max_items: int = typer.Option(2048, help="Ink patches sampled per page (kind=resnet18)."),
    backbone: Optional[Path] = typer.Option(
        None, help="Frozen ViT checkpoint, if it moved (kind=tokens)."),
    workers: int = typer.Option(4, help="CPU processes for patch extraction."),
    device: Optional[str] = typer.Option(None, help="cuda | mps | cpu (default: auto)."),
) -> None:
    """One 256-d vector per page; reads nothing but the page and the model."""
    from mole.xvlad.run import embed_folder

    matrix = embed_folder(checkpoint, input_dir, output, max_items=max_items,
                          device=device, backbone=backbone, workers=workers)
    console.print(f"[green]✓ {matrix.shape} → {output}[/green]")


# ---------------------------------------------------------------------- sup
@sup_app.command("cache")
def sup_cache(
    checkpoint: Path = typer.Argument(..., help="Base backbone checkpoint (frozen)."),
    labels_root: Path = typer.Argument(..., help="Dataset dir or pooled root with labels.csv."),
    cache_dir: Path = typer.Argument(..., help="Output dir for cache.npy + cache.index.json."),
    window_size: int = typer.Option(224, help="Window size (px)."),
    overlap: float = typer.Option(0.0, help="Window overlap fraction."),
    invert: bool = typer.Option(True, help="Invert intensity (raven wants white-on-black)."),
    fg_method: str = typer.Option("contrast", help="Foreground filter: contrast | raven | intensity."),
    batch_size: int = typer.Option(32, help="Window forward batch size."),
    include_unlabeled: bool = typer.Option(
        True, "--include-unlabeled/--labeled-only",
        help="Also cache the unlabeled pool (for the later `suggest` path). "
             "--labeled-only skips it: roughly halves this GPU pass and costs the "
             "head trainer nothing (unlabeled windows are never sampled)."),
    device: Optional[str] = typer.Option(None, help="cuda | mps | cpu (default: auto)."),
) -> None:
    """Cache one frozen-backbone descriptor per window (the one GPU pass)."""
    from mole.supervised.datasets import build_feature_cache, load_labeled_pairs

    index = load_labeled_pairs(labels_root)
    console.print(f"[cyan]{index.stats()}[/cyan]")
    build_feature_cache(checkpoint, index, cache_dir, window_size=window_size,
                        overlap=overlap, invert=invert, fg_method=fg_method,
                        batch_size=batch_size, device=device,
                        include_unlabeled=include_unlabeled)


@sup_app.command("tokens")
def sup_tokens(
    checkpoint: Path = typer.Argument(..., help="Base backbone checkpoint (frozen)."),
    labels_root: Path = typer.Argument(..., help="Dataset dir or pooled root with labels.csv."),
    cache_dir: Path = typer.Argument(..., help="Output dir for tokens.f16 + tokens.index.json."),
    max_tokens_per_page: int = typer.Option(
        2048, "--max-tokens-per-page",
        help="Seeded cap on foreground tokens kept per page — this sets the cache "
             "size (n_pages * cap * dim * 2 bytes). VLAD is saturated in token "
             "count, so 2048 is far past the point where more tokens move mAP; "
             "verify on your data by reproducing an archive's transductive VLAD "
             "from the cache. 0 = keep everything."),
    window_size: int = typer.Option(224, help="Window size (px)."),
    overlap: float = typer.Option(0.0, help="Window overlap fraction."),
    invert: bool = typer.Option(True, help="Invert intensity (raven wants white-on-black)."),
    fg_method: str = typer.Option("contrast", help="Foreground filter: contrast | raven | intensity."),
    batch_size: int = typer.Option(32, help="Window forward batch size."),
    seed: int = typer.Option(0, help="Seed for the per-page token subsample."),
    device: Optional[str] = typer.Option(None, help="cuda | mps | cpu (default: auto)."),
) -> None:
    """Cache foreground patch TOKENS per page — the GPU pass Tier 2 needs.

    `mole sup cache` stores one mean descriptor per window, which is the very
    statistic VLAD discards; a trainable aggregator needs the tokens themselves.
    Labeled and unlabeled pages are both cached, because a retrieval gallery is
    the whole archive. Afterwards, codebook fitting, NetVLAD training and page
    embeddings are all CPU over this one file.
    """
    from mole.supervised.datasets import load_labeled_pairs
    from mole.supervised.tokens import build_token_cache

    index = load_labeled_pairs(labels_root)
    console.print(f"[cyan]{index.stats()}[/cyan]")
    build_token_cache(checkpoint, index, cache_dir, window_size=window_size,
                      overlap=overlap, invert=invert, fg_method=fg_method,
                      max_tokens_per_page=max_tokens_per_page,
                      batch_size=batch_size, device=device, seed=seed)


@sup_app.command("train")
def sup_train(
    config: Path = typer.Argument(..., help="Config YAML with a `sup:` section."),
    checkpoint: Path = typer.Argument(..., help="Base backbone checkpoint (frozen)."),
    labels_root: Path = typer.Argument(..., help="Dataset dir or pooled root with labels.csv."),
    out: Optional[Path] = typer.Option(None, "--out", help="Run output dir (default: runs/sup_head)."),
    holdout_archive: Optional[str] = typer.Option(
        None, "--holdout-archive",
        help="Leave-one-archive-out fold: this archive contributes nothing to "
             "training OR model selection, so every one of its hands is an unseen "
             "class at eval time (no --holdout-hands needed — compare against the "
             "archive's usual full-gallery macro-mAP)."),
    cache: Optional[Path] = typer.Option(
        None, "--cache",
        help="Feature cache dir to reuse (default: <out>/cache). Point every LOAO "
             "fold at the same one so the GPU pass is paid once."),
) -> None:
    """Train the Tier-1 masked-SupCon head on cached descriptors (CPU/MPS friendly)."""
    from mole.supervised.metric import train_metric

    train_metric(config, checkpoint, labels_root, out,
                 holdout_archive=holdout_archive, cache_dir=cache)


# ------------------------------------------------------------------- models list/show
@models_app.command("list")
def models_list(
    models_root: Path = typer.Argument(Path("models"), help="Models root directory."),
) -> None:
    """Print the model lineage as a tree."""
    _todo("models list", phase=6)


@models_app.command("show")
def models_show(
    model_id: str = typer.Argument(..., help="Model ID, e.g. base@v2 or base@v3/stgallen@v1."),
    models_root: Path = typer.Argument(Path("models"), help="Models root directory."),
) -> None:
    """Print full provenance of one checkpoint."""
    _todo("models show", phase=6)


if __name__ == "__main__":
    app()
