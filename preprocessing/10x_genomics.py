"""\
S0 for the 10x Genomics embryonic mouse brain (E18, fresh) multiome.

Turns the Cell Ranger ARC 2.0.0 ``filtered_feature_bc_matrix`` into the two
signals GRETA consumes --- log-normalised expression and GAGAM promoter /
distal accessibility --- with the cell annotations MultiVelo published for this
dataset.

The pipeline is a chain of stages, each reading the previous stage's ``.h5ad``
from ``OUT`` and writing its own, so an expensive stage can be resumed on a
batch system without repeating the cheap ones:

===========  ==========================  =========================================
stage        reads                       writes
===========  ==========================  =========================================
``load``     10x matrix, annotations     ``rna_raw.h5ad``, ``atac_raw.h5ad``
``rna``      ``rna_raw.h5ad``            ``rna.h5ad``
``atac``     ``atac_raw.h5ad``, ``rna``  ``atac_peaks.h5ad``
``annotate`` ``atac_peaks.h5ad``         ``atac_annot.h5ad``
``gagam``    ``atac_annot.h5ad``         ``gagam_PDA.h5ad``, ``promoter_pairs.csv``
``check``    ``rna.h5ad``, ``gagam_PDA`` (figure only)
``markers``  ``rna.h5ad``                ``marker_check.png``, ``marker_scores.csv``
===========  ==========================  =========================================

Each stage also writes one diagnostic figure to ``OUT``.

Notes
-----
The cell annotations were produced by MultiVelo on the **1.0.0** release of this
dataset, while ``data/10x_genomics/download_data.sh`` pins **2.0.0**. Barcodes
transfer almost completely between the two releases, but the peak set does not:
the peaks used here are Cell Ranger ARC 2.0.0's, not MultiVelo's.

Gene models come from the same NCBI GRCm38.p6 GTF used for the SHARE-seq skin
data, so gene identity is shared across the two datasets. The 10x reference is
GENCODE-derived, so its symbols and the GTF's symbols are not identical; the
``check`` stage measures the overlap rather than assuming it.

Run
---
Locally::

    greta/.venv/bin/python preprocessing/10x_genomics.py --stage all --n-jobs 8

In the container, with ``greta/`` bound at ``/greta``::

    singularity exec --bind .:/greta greta.sif \\
        python /greta/preprocessing/10x_genomics.py --stage all --n-jobs 8
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from collections import Counter

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy.sparse import csc_matrix, csr_matrix, diags, hstack, triu

SEED = 42

GRETA_HOME = os.getcwd()
DATA = os.path.join(GRETA_HOME, "data", "10x_genomics")
GENOME_DIR = os.path.join(GRETA_HOME, "data", "mm10")
OUT = os.path.join(GRETA_HOME, "output", "10x_genomics")

CFG = dict(
    matrix_dir=os.path.join(DATA, "filtered_feature_bc_matrix"),
    annotation=os.path.join(DATA, "cell_annotations.tsv"),
    gtf=os.path.join(GENOME_DIR, "GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"),
    chr2acc= os.path.join(GENOME_DIR, "chr2acc"),
    ccre_cache=os.path.join(GENOME_DIR, "ccre"),
    genome="mm10",
    registry="v4",
    canonical_chroms=tuple([f"chr{i}" for i in range(1, 20)] + ["chrX", "chrY"]),
    clusters=("RG, Astro, OPC", "IPC", "V-SVZ", "Deeper Layer", "Upper Layer"),
    # scRNA-seq QC 
    min_counts=500,
    min_genes=250,
    max_pct_mito=20.0,
    min_cells_per_gene=3,
    target_sum=1e4,
    # scATAC-seq QC
    min_cells_per_peak=1,
    # GAGAM 
    tss_buffer_bp=500,
    distal_distance_max=250_000,
    coaccess_threshold="mean",
    metacell_k=50,
    max_metacells=None,
    # misc
    n_jobs=-1,
    check_genes=("Sox2", "Eomes", "Neurod2", "Aldh1l1", "Olig2"),
    marker_genes={
        "radial glia": ["Sox2", "Pax6", "Hes5", "Fabp7", "Slc1a3"],
        "cycling": ["Mki67", "Top2a", "Ccnd2"],
        "astrocyte": ["Aldh1l1", "Aqp4", "Gfap", "Sparcl1"],
        "OPC": ["Olig1", "Olig2", "Pdgfra", "Cspg4"],
        "intermediate progenitor": ["Eomes", "Neurog2", "Btg2", "Insm1"],
        "neuroblast": ["Neurod1", "Neurod2", "Sox11", "Dcx"],
        "deeper layer": ["Bcl11b", "Fezf2", "Tle4", "Foxp2"],
        "upper layer": ["Satb2", "Cux1", "Cux2", "Rorb"],
    },
)

# Okabe-Ito, colourblind-safe
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#D55E00",
             "#0072B2", "#CC79A7", "#F0E442", "#000000"]
GREY = "#9A9A9A"
FOCAL = "#0072B2"
ACCENT = "#D55E00"

def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def _peak_rss_gb() -> float:
    """Peak resident set size of this process, in GiB."""
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes
    return kb / (1024**2) if sys.platform == "linux" else kb / (1024**3)

def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "figure.constrained_layout.use": True,
    })

def _panel_letter(ax, letter: str) -> None:
    ax.text(-0.08, 1.06, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="right")

def _save_fig(fig, name: str) -> str:
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    return path

def _read(name: str) -> ad.AnnData:
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing")
    return ad.read_h5ad(path)

def _celltype_order(obs: pd.DataFrame) -> list[str]:
    return obs["celltype"].value_counts().index.tolist()

def _load(cfg: dict = CFG) -> None:
    """
    Read the 10x matrix, split the two modalities and attach the cell annotations.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Writes ``OUT/rna_raw.h5ad`` and ``OUT/atac_raw.h5ad`` (raw counts,
    annotated cells only) and the figure ``OUT/celltype_composition.png``.
    """

    mdir = cfg["matrix_dir"]
    features = pd.read_csv(
            os.path.join(mdir, "features.tsv.gz"), 
            sep="\t", header=None,
            names=["id", "name", "feature_type", "chrom", "chromStart", "chromEnd"],
            dtype={"chrom": str}
    )
    barcodes = pd.read_csv(
            os.path.join(mdir, "barcodes.tsv.gz"), 
            sep="\t", 
            header=None)[0].astype(str)
    _log(f"features {len(features)}, barcodes {len(barcodes)}")
    _log("feature types: " + ", ".join(
        f"{k}={v}" for k, v in features["feature_type"].value_counts().items()))

    X = mmread(os.path.join(mdir, "matrix.mtx.gz")).T.tocsr()
    assert X.shape == (len(barcodes), len(features)), "matrix does not match features/barcodes"

    is_gex = (features["feature_type"] == "Gene Expression").to_numpy()
    is_atac = (features["feature_type"] == "Peaks").to_numpy()

    ann = pd.read_csv(cfg["annotation"], sep="\t", index_col=0)
    ann.index = ann.index.astype(str)
    ann = ann[~ann.index.duplicated()]
    bc = pd.Index(barcodes.to_numpy(), name="barcode")
    shared = bc.intersection(ann.index)
    _log(f"barcodes: matrix {len(bc)}, annotated {len(ann)}, shared {len(shared)}; "
         f"matrix-only {len(bc.difference(ann.index))}, annotation-only "
         f"{len(ann.index.difference(bc))}")

    ann_in_matrix = ann.loc[shared]
    if cfg["clusters"]:
        selected = pd.Index([c for c in cfg["clusters"]])
        unknown = selected.difference(pd.Index(ann["celltype"].unique()))
        if len(unknown):
            raise ValueError(f"clusters not present in the annotation: {list(unknown)}")
        shared = pd.Index(ann_in_matrix.index[ann_in_matrix["celltype"].isin(selected)])
        _log(f"restricting to {len(selected)} cell types: {list(selected)}")
        _log(f"  kept {len(shared)} cells, dropped "
             f"{len(ann_in_matrix) - len(shared)} annotated cells of other types")

    keep = bc.isin(shared)

    # expression
    rna = ad.AnnData(
        X=X[keep][:, is_gex].copy(),
        obs=pd.DataFrame(index=bc[keep]),
        var=features.loc[is_gex, ["id", "name", "chrom", "chromStart", "chromEnd"]]
                    .set_index("name"))
    rna.var_names_make_unique()
    rna.obs["celltype"] = pd.Categorical(ann.loc[rna.obs_names, "celltype"].values)

    # accessibility
    peaks = features.loc[is_atac, ["chrom", "chromStart", "chromEnd"]].copy()
    peaks.index = pd.Index(
        peaks["chrom"] + ":" + peaks["chromStart"].astype(str) + "-" + peaks["chromEnd"].astype(str),
        name="peak")
    atac = ad.AnnData(X=X[keep][:, is_atac].copy(),
                      obs=pd.DataFrame(index=bc[keep]), var=peaks)
    atac.obs["celltype"] = rna.obs["celltype"].values

    for a, name in ((rna, "rna_raw.h5ad"), (atac, "atac_raw.h5ad")):
        a.write_h5ad(os.path.join(OUT, name))

    counts = rna.obs["celltype"].value_counts()

    # Every annotated cell type is drawn, the excluded ones hatched in grey, so the
    # subsetting decision is visible rather than implied by an absence.
    _style()
    all_counts = ann_in_matrix["celltype"].value_counts()
    kept_types = set(counts.index)
    labels = list(all_counts.index) + ["not annotated"]
    vals = list(all_counts.values) + [int((~bc.isin(ann_in_matrix.index)).sum())]
    is_kept = [lbl in kept_types for lbl in all_counts.index] + [False]

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.72,
                   color=[FOCAL if k else GREY for k in is_kept])
    for bar, k in zip(bars, is_kept):
        if not k:
            bar.set_hatch("///"), bar.set_edgecolor("white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("cells")
    ax.set_title(f"{len(shared)} cells retained of {len(ann_in_matrix)} annotated "
                 f"(hatched = excluded)")
    ax.bar_label(bars, padding=2, fontsize=6)
    ax.margins(x=0.16)
    _save_fig(fig, "celltype_composition.png")


def _rna(cfg: dict = CFG) -> None:
    """
    Quality-control and log1p-normalise the expression matrix.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the QC keys.

    Returns
    -------
    Nothing. Writes ``OUT/rna.h5ad`` with

    `.X`
        ``log1p(counts / size_factor * target_sum)``.
    `.layers['counts']`
        Raw counts.
    `.obs['total_counts']`, `.obs['n_genes_by_counts']`, `.obs['pct_counts_mt']`
        Per-cell QC statistics, named as
        :func:`scanpy.pp.calculate_qc_metrics` writes them.
    `.var['mt']`, `.var['n_cells_by_counts']`, ...
        Per-gene QC statistics from the same call.

    and the figure ``OUT/qc_rna.png``.
    """
    rna = _read("rna_raw.h5ad")
    rna.var["mt"] = rna.var_names.str.startswith("mt-")
    _log(f"mitochondrial genes: {int(rna.var['mt'].sum())}")

    sc.pp.calculate_qc_metrics(rna, qc_vars=["mt"], percent_top=None, log1p=False,
                               inplace=True)

    keep_counts, _ = sc.pp.filter_cells(rna, min_counts=cfg["min_counts"], inplace=False)
    keep_genes, _ = sc.pp.filter_cells(rna, min_genes=cfg["min_genes"], inplace=False)
    keep_mt = rna.obs["pct_counts_mt"].to_numpy() <= cfg["max_pct_mito"]
    drop = ~(keep_counts & keep_genes & keep_mt)
    if drop.any():
        _log("dropped per celltype:\n" + rna.obs.loc[drop, "celltype"].value_counts().to_string())

    _style()
    fig = _fig_qc_rna(rna, drop, cfg)

    rna = rna[~drop].copy()
    n_before = rna.n_vars
    sc.pp.filter_genes(rna, min_cells=cfg["min_cells_per_gene"])
    _log(f"genes: {n_before} -> {rna.n_vars} (detected in >= {cfg['min_cells_per_gene']} cells)")

    rna.layers["counts"] = rna.X.copy()
    sc.pp.normalize_total(rna, target_sum=cfg["target_sum"])
    sc.pp.log1p(rna)
    rna.uns["qc"] = {k: str(cfg[k]) for k in
                     ("min_counts", "min_genes", "max_pct_mito", "min_cells_per_gene",
                      "target_sum")}
    rna.write_h5ad(os.path.join(OUT, "rna.h5ad"))
    _save_fig(fig, "qc_rna.png")


def _fig_qc_rna(rna: ad.AnnData, drop: np.ndarray, cfg: dict):
    """Build the expression QC figure (returns the Figure; caller saves it)."""
    order = _celltype_order(rna.obs)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    specs = [("total_counts", "UMI counts", cfg["min_counts"], True),
             ("n_genes_by_counts", "genes detected", cfg["min_genes"], True),
             ("pct_counts_mt", "mitochondrial reads (%)", cfg["max_pct_mito"], False)]
    for ax, (col, lab, thr, logy), letter in zip(axes.ravel(), specs, "abc"):
        data = [rna.obs.loc[rna.obs["celltype"] == c, col].to_numpy() for c in order]
        parts = ax.violinplot(data, positions=np.arange(len(order)), widths=0.85,
                              showextrema=False, showmedians=True)
        for b in parts["bodies"]:
            b.set_facecolor(FOCAL), b.set_alpha(0.55), b.set_edgecolor("none")
        parts["cmedians"].set_color("black"), parts["cmedians"].set_linewidth(0.9)
        ax.axhline(thr, color=ACCENT, lw=0.9, ls="--")
        ax.set_xticks(np.arange(len(order)), order, rotation=55, ha="right")
        ax.set_ylabel(lab)
        if logy:
            ax.set_yscale("log")
        ax.set_title(f"threshold {thr:g} ({'below' if logy else 'above'} = dropped)")
        _panel_letter(ax, letter)

    ax = axes[1, 1]
    s = ax.scatter(rna.obs["total_counts"], rna.obs["n_genes_by_counts"],
                   c=rna.obs["pct_counts_mt"], s=3, cmap="viridis", linewidths=0,
                   rasterized=True)
    if drop.any():
        ax.scatter(rna.obs.loc[drop, "total_counts"], rna.obs.loc[drop, "n_genes_by_counts"],
                   s=16, facecolors="none", edgecolors=ACCENT, linewidths=0.6,
                   label=f"dropped ({int(drop.sum())})")
        ax.legend(loc="lower right")
    ax.set_xscale("log"), ax.set_yscale("log")
    # log minor-tick labels collide over this range; majors alone are legible
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("UMI counts"), ax.set_ylabel("genes detected")
    ax.set_title("library size and complexity track each other")
    fig.colorbar(s, ax=ax, label="mitochondrial reads (%)", fraction=0.046)
    _panel_letter(ax, "d")
    return fig


def _atac(cfg: dict = CFG) -> None:
    """
    Quality-control the peak matrix and restrict it to the cells kept by `_rna`.

    Peaks on non-canonical contigs are removed --- ``classify_peaks`` keeps only
    canonical chromosomes anyway --- as are peaks with no accessibility in the
    kept cells. The remaining peaks are sorted by chromosome and position,
    because the co-accessibility matrix written by the next stage is aligned to
    ``.var`` by position.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"canonical_chroms"` and
        `"min_cells_per_peak"`.

    Returns
    -------
    Nothing. Writes ``OUT/atac_peaks.h5ad``, a cells x peaks AnnData with

    `.X`
        Raw accessibility counts.
    `.obs['celltype']`, `.obs['n_peaks_acc']`
        Cell type and the number of accessible peaks (the GAGAM size factor).
    `.var['chrom']`, `.var['chromStart']`, `.var['chromEnd']`, `.var['n_cells']`
        Peak coordinates and detection count.

    and the figure ``OUT/qc_atac.png``.
    """
    atac = _read("atac_raw.h5ad")
    rna = _read("rna.h5ad")
    keep_cells = pd.Index(rna.obs_names)
    _log(f"restricting ATAC to the {len(keep_cells)} cells kept by the rna stage "
         f"(from {atac.n_obs})")
    atac = atac[keep_cells].copy()

    on_canon = atac.var["chrom"].isin(cfg["canonical_chroms"]).to_numpy()
    _log(f"peaks on non-canonical contigs: {int((~on_canon).sum())}")
    atac = atac[:, on_canon].copy()

    n_cells = np.asarray((atac.X > 0).sum(0)).ravel()
    atac.var["n_cells"] = n_cells
    keep_peaks = n_cells >= cfg["min_cells_per_peak"]
    _log(f"peaks with < {cfg['min_cells_per_peak']} accessible cells: "
         f"{int((~keep_peaks).sum())}")
    atac = atac[:, keep_peaks].copy()

    atac.var["chromStart"] = atac.var["chromStart"].astype(int)
    atac.var["chromEnd"] = atac.var["chromEnd"].astype(int)
    order = atac.var.sort_values(["chrom", "chromStart", "chromEnd"], kind="mergesort").index
    atac = atac[:, order].copy()

    atac.obs["n_peaks_acc"] = np.asarray((atac.X > 0).sum(1)).ravel()
    atac.obs["total_fragments_in_peaks"] = np.asarray(atac.X.sum(1)).ravel()
    atac.uns["qc"] = {k: str(cfg[k]) for k in ("min_cells_per_peak",)}
    atac.write_h5ad(os.path.join(OUT, "atac_peaks.h5ad"))

    _style()
    order_ct = _celltype_order(atac.obs)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    ax = axes[0]
    data = [atac.obs.loc[atac.obs["celltype"] == c, "n_peaks_acc"].to_numpy() for c in order_ct]
    parts = ax.violinplot(data, positions=np.arange(len(order_ct)), widths=0.85,
                          showextrema=False, showmedians=True)
    for b in parts["bodies"]:
        b.set_facecolor(FOCAL), b.set_alpha(0.55), b.set_edgecolor("none")
    parts["cmedians"].set_color("black"), parts["cmedians"].set_linewidth(0.9)
    ax.set_xticks(np.arange(len(order_ct)), order_ct, rotation=55, ha="right")
    ax.set_ylabel("accessible peaks per cell label")
    med = np.array([np.median(d) for d in data])
    _panel_letter(ax, "a")

    ax = axes[1]
    width = (atac.var["chromEnd"] - atac.var["chromStart"]).to_numpy()
    ax.hist(width, bins=60, color=FOCAL)
    ax.set_xlabel("peak width (bp)"), ax.set_ylabel("peaks")
    _panel_letter(ax, "b")

    ax = axes[2]
    rate = 100.0 * atac.var["n_cells"].to_numpy() / atac.n_obs
    ax.hist(rate, bins=np.logspace(np.log10(max(rate.min(), 1e-2)), np.log10(100), 60),
            color=FOCAL)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("cells accessible (%)"), ax.set_ylabel("peaks")
    _panel_letter(ax, "c")
    _save_fig(fig, "qc_atac.png")


def _annotate(cfg: dict = CFG) -> None:
    """
    Label peaks with ENCODE SCREEN cCREs and compute peak co-accessibility.

    Labels come from :func:`pygagam.pp.classify_peaks`; co-accessibility from
    :func:`pygagam.tl.coaccessibility`, CIRCE on k-NN metacells.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). 

    Returns
    -------
    Nothing. Writes ``OUT/atac_annot.h5ad`` --- the peak matrix plus

    `.var['cCRE_label']`
        ``;``-separated cCRE labels, empty when the peak overlaps none.
    `.varp['atac_network']`
        Symmetric sparse peak x peak co-accessibility, carrying a unit diagonal
        (each peak's self-correlation). Count unordered pairs from the strict
        upper triangle, not by halving ``nnz``.

    and the figure ``OUT/ccre_coaccess.png``.

    Raises
    ------
    AssertionError
        If fewer than 99% of the links join peaks on the same chromosome within
        500 kb, i.e. the co-accessibility matrix is not aligned with ``.var``.
    """
    import pygagam as pg

    atac = _read("atac_peaks.h5ad")
    os.makedirs(cfg["ccre_cache"], exist_ok=True)

    pg.pp.classify_peaks(atac, genome=cfg["genome"], registry=cfg["registry"],
                         cache_dir=cfg["ccre_cache"])
    lab = atac.var["cCRE_label"].astype(str)
    _log(f"classify_peaks")
    _log(f"  peaks with no cCRE: {(lab == '').mean():.1%}")
    _log(f"  peaks carrying PLS : {lab.str.contains('PLS').mean():.1%}")
    _log(f"  peaks carrying dELS: {lab.str.contains('dELS').mean():.1%}")

    _log(f"coaccessibility")
    pg.tl.coaccessibility(atac, genome=cfg["genome"], mode="metacells",
                          metacell_k=cfg["metacell_k"], max_metacells=cfg["max_metacells"],
                          n_jobs=cfg["n_jobs"], seed=SEED)

    # CIRCE builds local links only: verify the matrix is aligned with .var before use.
    # Co-accessibility matrix is symmetric -> saving strict upper triangular
    u = triu(atac.varp["atac_network"], k=1).tocoo()
    # Check for each pair whether they are withing 500kb from each other:
    # Meaning: same chromosome, mean point (start + end // 2) less than 500kb 
    chrom = atac.var["chrom"].to_numpy()
    centre = (atac.var["chromStart"].to_numpy() + atac.var["chromEnd"].to_numpy()) // 2
    same_chrom = chrom[u.row] == chrom[u.col]
    dist = np.abs(centre[u.row] - centre[u.col])
    near = same_chrom & (dist <= 500_000)
    _log(f"links on same chromosome within 500 kb: {near.mean():.2%}")
    assert near.mean() > 0.99, "co-accessibility matrix is not aligned with atac.var"
    n_self = int((atac.varp["atac_network"].diagonal() != 0).sum())
    _log(f"co-accessible pairs: {u.nnz}, positive: {int((u.data > 0).sum())} "
         f"(excluding {n_self} self-links on the diagonal)")

    atac.uns["greta_coaccess"] = {
        "metacell_k": str(cfg["metacell_k"]), "max_metacells": str(cfg["max_metacells"]),
        "n_jobs": str(cfg["n_jobs"]), "seed": str(SEED)}
    atac.write_h5ad(os.path.join(OUT, "atac_annot.h5ad"))

    _style()
    _save_fig(_fig_ccre_coaccess(atac, cfg), "ccre_coaccess.png")


def _fig_ccre_coaccess(atac: ad.AnnData, cfg: dict = CFG):
    """
    Build the cCRE / co-accessibility figure from an annotated peak object.

    The label vocabulary is read from the data rather than hard-coded: the
    registries differ (SCREEN V4 writes ``CA-CTCF`` and ``CA-H3K4me3`` where V3
    wrote ``CTCF-only`` and ``DNase-H3K4me3``), and a hard-coded list silently
    renders absent classes as 0%.

    Parameters
    ----------
    atac
        Output of `_annotate` --- needs ``var['cCRE_label']`` and
        ``varp['atac_network']``.
    cfg
        Configuration dictionary (see `CFG`). Uses `"distal_distance_max"`.

    Returns
    -------
    The :class:`~matplotlib.figure.Figure`; the caller saves it.
    """
    lab = atac.var["cCRE_label"].astype(str)
    counts: Counter = Counter()
    for s in lab:
        if s:
            counts.update(s.split(";"))
    items = counts.most_common()
    names = [k for k, _ in items] + ["no cCRE"]
    frac = [100.0 * v / atac.n_vars for _, v in items] + [100.0 * float((lab == "").mean())]
    cols = [ACCENT if n == "PLS" else FOCAL if n == "dELS" else GREY for n in names]

    u = triu(atac.varp["atac_network"], k=1).tocoo()
    centre = (atac.var["chromStart"].to_numpy() + atac.var["chromEnd"].to_numpy()) // 2
    dist = np.abs(centre[u.row] - centre[u.col])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    bars = ax.barh(np.arange(len(names)), frac, color=cols, height=0.72)
    bars[-1].set_hatch("///"), bars[-1].set_edgecolor("white")
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("peaks carrying the label (%)")
    pls = dict(items).get("PLS", 0) / atac.n_vars
    dels = dict(items).get("dELS", 0) / atac.n_vars
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=6)
    ax.margins(x=0.18)
    _panel_letter(ax, "a")

    ax = axes[1]
    pos = u.data > 0
    ax.hist(dist[pos] / 1e3, bins=60, color=FOCAL)
    ax.axvline(cfg["distal_distance_max"] / 1e3, color=ACCENT, lw=0.9, ls="--")
    ax.set_xlabel("distance between peak centres (kb)")
    ax.set_ylabel("positive links")
    kept = float((dist[pos] <= cfg["distal_distance_max"]).mean())
    _panel_letter(ax, "b")
    return fig


def _gagam(cfg: dict = CFG) -> None:
    """
    Compute promoter (P), distal (D) and total (A) gene activity with pygagam.

    Promoter peaks are assigned to genes by GAGAM v1.2 Eq. 1
    (:func:`pygagam.tl.identify_promoter_peaks`); P is the promoter
    contribution, D the contribution of co-accessible distal (dELS) peaks, and
    A = P + D. Activities are divided by a cell size factor (accessible peaks
    per cell over their median) and ``log1p``-transformed, so
    ``P, D = log1p(raw / size_factor)`` and
    ``A = log1p((P_raw + D_raw) / size_factor)``.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"gtf"`, `"chr2acc"`,
        `"tss_buffer_bp"`, `"distal_distance_max"` and `"coaccess_threshold"`.

    Returns
    -------
    Nothing. Writes ``OUT/promoter_pairs.csv`` and ``OUT/gagam_PDA.h5ad``, a
    cells x genes AnnData with

    `.X`, `.layers['A']`
        Total activity.
    `.layers['P']`, `.layers['D']`
        Promoter and distal activity.
    `.layers['P_raw']`, `.layers['D_raw']`
        Untransformed promoter and distal activity.
    `.obs['size_factor']`
        Cell size factor.
    `.var['n_cells_P']`, `.var['n_cells_D']`, `.var['has_enhancer_link']`
        Per-gene detection counts and whether any distal link exists.

    and the figure ``OUT/gagam_summary.png``.
    """
    import pygagam as pg

    atac = _read("atac_annot.h5ad")
    for key in ("gtf", "chr2acc"):
        if not os.path.exists(cfg[key]):
            raise FileNotFoundError(f"{cfg[key]} is missing")

    genome = pg.pp.load_genome(cfg["gtf"], cfg["chr2acc"], name=cfg["genome"])
    _log(f"genes in genome: {len(genome.genes)}")

    pairs = pg.tl.identify_promoter_peaks(atac, genome, tss_buffer_bp=cfg["tss_buffer_bp"])
    pairs.to_csv(os.path.join(OUT, "promoter_pairs.csv"), index=False)
    _log(f"promoter pairs: {len(pairs)}  genes: {pairs.gene.nunique()}  "
         f"peaks: {pairs.peak.nunique()}")

    Pc = pg.tl.promoter_contribution(atac, pairs)
    Dc = pg.tl.enhancer_contribution(
        atac, pairs, distal_distance_max=cfg["distal_distance_max"],
        coaccess_threshold=cfg["coaccess_threshold"])

    genes = pd.Index(Pc.var_names)
    cells = atac.obs_names
    P_raw = csr_matrix(Pc[cells, genes].X, dtype=np.float32)
    d_idx = pd.Index(Dc.var_names).get_indexer(genes)
    Dd = csc_matrix(Dc[cells].X, dtype=np.float32)
    cols = [Dd[:, j] if j >= 0 else csc_matrix((len(cells), 1), dtype=np.float32)
            for j in d_idx]
    D_raw = hstack(cols).tocsr()

    s = atac.obs["n_peaks_acc"].to_numpy(dtype=np.float64)
    s = s / np.median(s)
    Sinv = diags(1.0 / s)
    P, D = (Sinv @ P_raw).tocsr(), (Sinv @ D_raw).tocsr()
    for name, M in (("P", P), ("D", D)):
        assert M.nnz == 0 or M.data.min() >= 0, f"{name} has negative activities; log1p undefined"
    P, D = (sc.pp.log1p(M, copy=True) for M in (P, D))

    out = ad.AnnData(X=P+D, obs=atac.obs.copy(), var=pd.DataFrame(index=genes))
    out.obs["size_factor"] = s
    out.layers.update(P=P, D=D)
    out.var["n_cells_P"] = np.asarray((P_raw > 0).sum(0)).ravel()
    out.var["n_cells_D"] = np.asarray((D_raw > 0).sum(0)).ravel()
    out.var["has_enhancer_link"] = out.var["n_cells_D"] > 0
    out.uns["greta_gagam"] = {k: str(v) for k, v in cfg.items() if k != "check_genes"}
    out.write_h5ad(os.path.join(OUT, "gagam_PDA.h5ad"))
    _log(f"wrote {os.path.join(OUT, 'gagam_PDA.h5ad')}  {out.shape}")

    v = out.var
    _log(f"genes: {out.n_vars}")
    _log(f"  with >= 1 enhancer link      : {v['has_enhancer_link'].mean():.1%}")
    _log(f"  D non-zero in >= 5% of cells : {(v['n_cells_D'] >= 0.05 * out.n_obs).mean():.1%}")
    _log(f"  P non-zero in >= 5% of cells : {(v['n_cells_P'] >= 0.05 * out.n_obs).mean():.1%}")

    _style()
    _save_fig(_fig_gagam_summary(out), "gagam_summary.png")


def _fig_gagam_summary(out: ad.AnnData):
    """
    Build the GAGAM activity figure from the P/D/A object.

    Parameters
    ----------
    out
        Output of `_gagam`.

    Returns
    -------
    The :class:`~matplotlib.figure.Figure`; the caller saves it.
    """
    v = out.var
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    rp = 100.0 * v["n_cells_P"].to_numpy() / out.n_obs
    rd = 100.0 * v["n_cells_D"].to_numpy() / out.n_obs
    bins = np.linspace(0, 100, 51)
    ax.hist(rp, bins=bins, color=ACCENT, alpha=0.75, label="promoter (P)")
    ax.hist(rd, bins=bins, color=FOCAL, alpha=0.75, label="distal (D)")
    ax.set_yscale("log")
    ax.set_xlabel("cells with non-zero activity (%)"), ax.set_ylabel("genes")
    ax.set_title(f"median per-gene coverage: P {np.median(rp):.0f}%, D {np.median(rd):.0f}%")
    ax.legend(loc="upper right")
    _panel_letter(ax, "a")

    ax = axes[1]
    mp = np.asarray(out.layers["P"].mean(0)).ravel()
    mdl = np.asarray(out.layers["D"].mean(0)).ravel()
    link = v["has_enhancer_link"].to_numpy()
    ax.scatter(mp[~link], mdl[~link], s=3, color=GREY, linewidths=0, rasterized=True,
               label=f"no distal link ({int((~link).sum())})")
    ax.scatter(mp[link], mdl[link], s=3, color=FOCAL, linewidths=0, rasterized=True,
               label=f"distal link ({int(link.sum())})")
    ax.set_xlabel("mean promoter activity P"), ax.set_ylabel("mean distal activity D")
    ok = np.isfinite(mp) & np.isfinite(mdl)
    rho = np.corrcoef(pd.Series(mp[ok]).rank(), pd.Series(mdl[ok]).rank())[0, 1]
    ax.set_title(f"P and D rank-correlation (rho = {rho:.2f})")
    ax.legend(loc="upper left", markerscale=3)
    ax.margins(0.04)
    _panel_letter(ax, "b")
    return fig


def _markers(cfg: dict = CFG) -> None:
    """
    Check the transferred cell-type labels against canonical markers.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"marker_genes"` and
        `"clusters"`.

    Returns
    -------
    Nothing. Writes ``OUT/marker_check.png`` and ``OUT/marker_scores.csv``
    (cell types x marker groups).
    """
    rna = _read("rna.h5ad")

    panel, absent = {}, {}
    for group, genes in cfg["marker_genes"].items():
        panel[group] = [g for g in genes if g in rna.var_names]
        missing = [g for g in genes if g not in rna.var_names]
        if missing:
            absent[group] = missing
    if absent:
        _log(f"markers absent from the matrix, dropped from the panel: {absent}")
    panel = {g: v for g, v in panel.items() if v}

    present = set(rna.obs["celltype"].astype(str))
    order = ([c for c in cfg["clusters"] if c in present] if cfg["clusters"]
             else _celltype_order(rna.obs))
    rna.obs["celltype"] = pd.Categorical(rna.obs["celltype"].astype(str),
                                         categories=order, ordered=True)

    genes = [g for v in panel.values() for g in v]
    means = pd.DataFrame(
        {g: [float(np.asarray(rna[(rna.obs["celltype"] == c).to_numpy(), g].X.mean()))
             for c in order] for g in genes},
        index=order)
    rng = means.max(axis=0) - means.min(axis=0)
    scaled = (means - means.min(axis=0)) / rng.replace(0.0, np.nan)
    scores = pd.DataFrame({grp: scaled[v].mean(axis=1) for grp, v in panel.items()},
                          index=order)
    scores.to_csv(os.path.join(OUT, "marker_scores.csv"))
    _log("marker-group score per cell type (mean scaled expression):\n"
         + scores.round(2).to_string())
    for c in order:
        ranked = scores.loc[c].sort_values(ascending=False)
        _log(f"  {c:16s} highest: {ranked.index[0]} ({ranked.iloc[0]:.2f}), "
             f"then {ranked.index[1]} ({ranked.iloc[1]:.2f})")

    _style()
    dp = sc.pl.dotplot(rna, panel, groupby="celltype", categories_order=order,
                       standard_scale="var", show=False, return_fig=True)
    dp.style(cmap="viridis", dot_edge_color="black", dot_edge_lw=0.2, grid=True)
    dp.legend(colorbar_title="mean expression\nscaled per gene",
              size_title="fraction of cells\nexpressing (%)")
    path = os.path.join(OUT, "marker_check.png")
    dp.savefig(path)
    plt.close("all")
    _log(f"wrote {path}")


STAGES = {"load": _load, "rna": _rna, "atac": _atac,
          "annotate": _annotate, "gagam": _gagam, "check": _check,
          "markers": _markers}


def run(stage: str = "all", cfg: dict = CFG) -> None:
    """
    Run one stage, or every stage in order.

    Parameters
    ----------
    stage
        A key of `STAGES`, or ``"all"``.
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Nothing. Each stage writes its outputs to ``OUT``.
    """
    np.random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    names = list(STAGES) if stage == "all" else [stage]
    for name in names:
        _log(f"=== stage {name} ===")
        STAGES[name](cfg)
    _log(f"done; peak RSS {_peak_rss_gb():.1f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", default="all", choices=list(STAGES) + ["all"],
                        help="stage to run (default: all)")
    parser.add_argument("--n-jobs", type=int, default=CFG["n_jobs"],
                        help="workers for co-accessibility")
    parser.add_argument("--max-metacells", type=int, default=None,
                        help="cap the number of metacells if memory is the binding constraint")
    parser.add_argument("--out", type=str, default=None,
                        help=f"output folder (default: {OUT})")
    args = parser.parse_args()
    CFG["n_jobs"] = args.n_jobs
    if args.max_metacells is not None:
        CFG["max_metacells"] = args.max_metacells
    if args.out is not None:
        OUT = args.out
    run(args.stage, CFG)
