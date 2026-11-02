from __future__ import annotations

import os
import time
from collections import Counter
from typing import Callable

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csc_matrix, csr_matrix, diags, hstack, triu

SEED = 42

GRETA_HOME = os.getcwd()

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#D55E00",
             "#0072B2", "#CC79A7", "#F0E442", "#000000"]
GREY = "#9A9A9A"
FOCAL = "#0072B2"
ACCENT = "#D55E00"

_NOT_PARAMS = ("check_genes", "marker_genes")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "figure.constrained_layout.use": True,
    })


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.08, 1.06, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="right")


def save_fig(fig, out: str, name: str) -> str:
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def read_h5ad(out: str, name: str) -> ad.AnnData:
    path = os.path.join(out, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing")
    return ad.read_h5ad(path)


def celltype_order(obs: pd.DataFrame) -> list[str]:
    return obs["celltype"].value_counts().index.tolist()


def peak_names(peaks: pd.DataFrame) -> pd.Index:
    """``chrom:chromStart-chromEnd`` index for a BED-like frame."""
    return pd.Index(peaks["chrom"] + ":" + peaks["chromStart"].astype(str) + "-"
                    + peaks["chromEnd"].astype(str), name="peak")


def _violins(ax, data: list[np.ndarray], labels: list[str]) -> None:
    parts = ax.violinplot(data, positions=np.arange(len(labels)), widths=0.85,
                          showextrema=False, showmedians=True)
    for b in parts["bodies"]:
        b.set_facecolor(FOCAL), b.set_alpha(0.55), b.set_edgecolor("none")
    parts["cmedians"].set_color("black"), parts["cmedians"].set_linewidth(0.9)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=55, ha="right")


def select_clusters(ann: pd.DataFrame, ann_in_matrix: pd.DataFrame,
                    clusters) -> pd.Index:
    """
    Barcodes of the annotated cells in the matrix belonging to `clusters`.

    Parameters
    ----------
    ann
        Full annotation, with a ``celltype`` column.
    ann_in_matrix
        The rows of `ann` whose barcode is in the matrix.
    clusters
        Cell types to keep; falsy keeps every annotated cell.

    Raises
    ------
    ValueError
        If a requested cluster is absent from the annotation.
    """
    if not clusters:
        return pd.Index(ann_in_matrix.index)
    selected = pd.Index(list(clusters))
    unknown = selected.difference(pd.Index(ann["celltype"].unique()))
    if len(unknown):
        raise ValueError(f"clusters not present in the annotation: {list(unknown)}")
    shared = pd.Index(ann_in_matrix.index[ann_in_matrix["celltype"].isin(selected)])
    log(f"restricting to {len(selected)} cell types: {list(selected)}")
    log(f"  kept {len(shared)} cells, dropped "
        f"{len(ann_in_matrix) - len(shared)} annotated cells of other types")
    return shared


def fig_celltype_composition(ann_in_matrix: pd.DataFrame, kept_types,
                             n_retained: int, n_unannotated: int,
                             figsize=(4.6, 3.2), margin_x: float = 0.16,
                             show_zero_unannotated: bool = True):
    """
    Bar chart of every annotated cell type, the excluded ones hatched in grey,
    so the subsetting decision is visible rather than implied by an absence.

    Returns the :class:`~matplotlib.figure.Figure`; the caller saves it.
    """
    all_counts = ann_in_matrix["celltype"].value_counts()
    kept_types = set(kept_types)
    labels = list(all_counts.index)
    vals = list(all_counts.values)
    is_kept = [lbl in kept_types for lbl in labels]
    if n_unannotated or show_zero_unannotated:
        labels, vals, is_kept = (labels + ["not annotated"], vals + [n_unannotated],
                                 is_kept + [False])

    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.72,
                   color=[FOCAL if k else GREY for k in is_kept])
    for bar, k in zip(bars, is_kept):
        if not k:
            bar.set_hatch("///"), bar.set_edgecolor("white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("cells")
    ax.set_title(f"{n_retained} cells retained of {len(ann_in_matrix)} annotated "
                 f"(hatched = excluded)")
    ax.bar_label(bars, padding=2, fontsize=6)
    ax.margins(x=margin_x)
    return fig

def qc_normalise_rna(rna: ad.AnnData, cfg: dict) -> None:
    """
    Quality-control and log1p-normalise a raw-count expression object.

    Parameters
    ----------
    rna
        Cells x genes raw counts with ``obs['celltype']``.
    cfg
        Configuration dictionary. Uses the QC keys and ``out``.

    Returns
    -------
    Nothing. Writes ``out/rna.h5ad`` with

    `.X`
        ``log1p(counts / size_factor * target_sum)``.
    `.layers['counts']`
        Raw counts.
    `.obs['total_counts']`, `.obs['n_genes_by_counts']`, `.obs['pct_counts_mt']`
        Per-cell QC statistics, named as
        :func:`scanpy.pp.calculate_qc_metrics` writes them.
    `.var['mt']`, `.var['n_cells_by_counts']`, ...
        Per-gene QC statistics from the same call.

    and the figure ``out/qc_rna.png``.
    """
    rna.var["mt"] = rna.var_names.str.startswith("mt-")
    log(f"mitochondrial genes: {int(rna.var['mt'].sum())}")

    sc.pp.calculate_qc_metrics(rna, qc_vars=["mt"], percent_top=None, log1p=False,
                               inplace=True)
    log("per-cell depth: median UMI "
        f"{np.median(rna.obs['total_counts']):.0f}, median genes "
        f"{np.median(rna.obs['n_genes_by_counts']):.0f}")

    keep_counts, _ = sc.pp.filter_cells(rna, min_counts=cfg["min_counts"], inplace=False)
    keep_genes, _ = sc.pp.filter_cells(rna, min_genes=cfg["min_genes"], inplace=False)
    keep_mt = rna.obs["pct_counts_mt"].to_numpy() <= cfg["max_pct_mito"]
    log(f"cells failing each threshold: counts {int((~keep_counts).sum())}, "
        f"genes {int((~keep_genes).sum())}, mito {int((~keep_mt).sum())}")
    drop = ~(keep_counts & keep_genes & keep_mt)
    if drop.any():
        log("dropped per celltype:\n"
            + rna.obs.loc[drop, "celltype"].value_counts().to_string())

    style()
    fig = fig_qc_rna(rna, drop, cfg)

    rna = rna[~drop].copy()
    n_before = rna.n_vars
    sc.pp.filter_genes(rna, min_cells=cfg["min_cells_per_gene"])
    log(f"genes: {n_before} -> {rna.n_vars} (detected in >= {cfg['min_cells_per_gene']} cells)")

    rna.layers["counts"] = rna.X.copy()
    sc.pp.normalize_total(rna, target_sum=cfg["target_sum"])
    sc.pp.log1p(rna)
    rna.uns["qc"] = {k: str(cfg[k]) for k in
                     ("min_counts", "min_genes", "max_pct_mito", "min_cells_per_gene",
                      "target_sum")}
    rna.write_h5ad(os.path.join(cfg["out"], "rna.h5ad"))
    log(f"wrote rna.h5ad {rna.shape}")
    save_fig(fig, cfg["out"], "qc_rna.png")


def fig_qc_rna(rna: ad.AnnData, drop: np.ndarray, cfg: dict):
    """Build the expression QC figure (returns the Figure; caller saves it)."""
    titles = cfg.get("fig_titles", True)
    order = celltype_order(rna.obs)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    specs = [("total_counts", "UMI counts", cfg["min_counts"], True),
             ("n_genes_by_counts", "genes detected", cfg["min_genes"], True),
             ("pct_counts_mt", "mitochondrial reads (%)", cfg["max_pct_mito"], False)]
    for ax, (col, lab, thr, logy), letter in zip(axes.ravel(), specs, "abc"):
        data = [rna.obs.loc[rna.obs["celltype"] == c, col].to_numpy() for c in order]
        _violins(ax, data, order)
        ax.axhline(thr, color=ACCENT, lw=0.9, ls="--")
        ax.set_ylabel(lab)
        if logy:
            ax.set_yscale("log")
        side = "below" if logy else "above"
        if titles:
            vals = rna.obs[col].to_numpy()
            n_fail = int((vals < thr).sum()) if logy else int((vals > thr).sum())
            ax.set_title(f"threshold {thr:g}: {n_fail} cells {side}")
        else:
            ax.set_title(f"threshold {thr:g} ({side} = dropped)")
        panel_letter(ax, letter)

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
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("UMI counts"), ax.set_ylabel("genes detected")
    if titles:
        lr = np.corrcoef(np.log10(rna.obs["total_counts"] + 1),
                         np.log10(rna.obs["n_genes_by_counts"] + 1))[0, 1]
        ax.set_title(f"library size vs complexity (log-log r = {lr:.2f})")
    else:
        ax.set_title("library size and complexity track each other")
    fig.colorbar(s, ax=ax, label="mitochondrial reads (%)", fraction=0.046)
    panel_letter(ax, "d")
    return fig


def stage_atac(cfg: dict) -> None:
    """
    Quality-control the peak matrix and restrict it to the cells kept by the
    rna stage.

    Peaks on non-canonical contigs are removed --- ``classify_peaks`` keeps only
    canonical chromosomes anyway --- as are peaks with no accessibility in the
    kept cells. The remaining peaks are sorted by chromosome and position,
    because the co-accessibility matrix written by the next stage is aligned to
    ``.var`` by position (and some inputs, e.g. the SHARE-seq BED, are not
    position-sorted).

    Parameters
    ----------
    cfg
        Configuration dictionary. Uses `"canonical_chroms"`,
        `"min_cells_per_peak"` and `"out"`.

    Returns
    -------
    Nothing. Writes ``out/atac_peaks.h5ad``, a cells x peaks AnnData with

    `.X`
        Raw accessibility counts.
    `.obs['celltype']`, `.obs['n_peaks_acc']`
        Cell type and the number of accessible peaks (the GAGAM size factor).
    `.var['chrom']`, `.var['chromStart']`, `.var['chromEnd']`, `.var['n_cells']`
        Peak coordinates and detection count.

    and the figure ``out/qc_atac.png``.
    """
    out = cfg["out"]
    atac = read_h5ad(out, "atac_raw.h5ad")
    rna = read_h5ad(out, "rna.h5ad")
    keep_cells = pd.Index(rna.obs_names)
    log(f"restricting ATAC to the {len(keep_cells)} cells kept by the rna stage "
        f"(from {atac.n_obs})")
    atac = atac[keep_cells].copy()

    on_canon = atac.var["chrom"].isin(cfg["canonical_chroms"]).to_numpy()
    log(f"peaks on non-canonical contigs: {int((~on_canon).sum())}")
    atac = atac[:, on_canon].copy()

    n_cells = np.asarray((atac.X > 0).sum(0)).ravel()
    atac.var["n_cells"] = n_cells
    keep_peaks = n_cells >= cfg["min_cells_per_peak"]
    log(f"peaks with < {cfg['min_cells_per_peak']} accessible cells: "
        f"{int((~keep_peaks).sum())}")
    atac = atac[:, keep_peaks].copy()

    atac.var["chromStart"] = atac.var["chromStart"].astype(int)
    atac.var["chromEnd"] = atac.var["chromEnd"].astype(int)
    order = atac.var.sort_values(["chrom", "chromStart", "chromEnd"], kind="mergesort").index
    atac = atac[:, order].copy()

    atac.obs["n_peaks_acc"] = np.asarray((atac.X > 0).sum(1)).ravel()
    atac.obs["total_fragments_in_peaks"] = np.asarray(atac.X.sum(1)).ravel()
    s = atac.obs["n_peaks_acc"].to_numpy(dtype=float)
    log(f"accessible peaks per cell: median {np.median(s):.0f}, "
        f"min {s.min():.0f}, max {s.max():.0f}")
    atac.uns["qc"] = {k: str(cfg[k]) for k in ("min_cells_per_peak",)}
    atac.write_h5ad(os.path.join(out, "atac_peaks.h5ad"))
    log(f"wrote atac_peaks.h5ad {atac.shape}")

    style()
    save_fig(fig_qc_atac(atac, cfg), out, "qc_atac.png")


def fig_qc_atac(atac: ad.AnnData, cfg: dict):
    """Build the accessibility QC figure (returns the Figure; caller saves it)."""
    titles = cfg.get("fig_titles", True)
    order_ct = celltype_order(atac.obs)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    ax = axes[0]
    data = [atac.obs.loc[atac.obs["celltype"] == c, "n_peaks_acc"].to_numpy()
            for c in order_ct]
    _violins(ax, data, order_ct)
    ax.set_ylabel("accessible peaks per cell" if titles
                  else "accessible peaks per cell label")
    if titles:
        med = np.array([np.median(d) for d in data])
        ax.set_title(f"median {med.min():.0f}-{med.max():.0f} across labels")
    panel_letter(ax, "a")

    ax = axes[1]
    width = (atac.var["chromEnd"] - atac.var["chromStart"]).to_numpy()
    ax.hist(width, bins=60, color=FOCAL)
    ax.set_xlabel("peak width (bp)"), ax.set_ylabel("peaks")
    if titles:
        ax.set_title(f"width {width.min()}-{width.max()} bp")
    panel_letter(ax, "b")

    ax = axes[2]
    rate = 100.0 * atac.var["n_cells"].to_numpy() / atac.n_obs
    ax.hist(rate, bins=np.logspace(np.log10(max(rate.min(), 1e-2)), np.log10(100), 60),
            color=FOCAL)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("cells accessible (%)"), ax.set_ylabel("peaks")
    if titles:
        ax.set_title(f"{(rate < 5).mean():.0%} of peaks open in < 5% of cells")
    panel_letter(ax, "c")
    return fig


def stage_annotate(cfg: dict) -> None:
    """
    Label peaks with ENCODE SCREEN cCREs and compute peak co-accessibility.

    Labels come from :func:`pygagam.pp.classify_peaks`; co-accessibility from
    :func:`pygagam.tl.coaccessibility`, CIRCE on k-NN metacells.

    Parameters
    ----------
    cfg
        Configuration dictionary.

    Returns
    -------
    Nothing. Writes ``out/atac_annot.h5ad`` --- the peak matrix plus

    `.var['cCRE_label']`
        ``;``-separated cCRE labels, empty when the peak overlaps none.
    `.varp['atac_network']`
        Symmetric sparse peak x peak co-accessibility, carrying a unit diagonal
        (each peak's self-correlation). Count unordered pairs from the strict
        upper triangle, not by halving ``nnz``.

    and the figure ``out/ccre_coaccess.png``.

    Raises
    ------
    AssertionError
        If fewer than 99% of the links join peaks on the same chromosome within
        500 kb, i.e. the co-accessibility matrix is not aligned with ``.var``.
    """
    import pygagam as pg

    out = cfg["out"]
    atac = read_h5ad(out, "atac_peaks.h5ad")
    os.makedirs(cfg["ccre_cache"], exist_ok=True)

    pg.pp.classify_peaks(atac, genome=cfg["genome"], registry=cfg["registry"],
                         cache_dir=cfg["ccre_cache"])
    lab = atac.var["cCRE_label"].astype(str)
    log("classify_peaks")
    log(f"  peaks with no cCRE: {(lab == '').mean():.1%}")
    log(f"  peaks carrying PLS : {lab.str.contains('PLS').mean():.1%}")
    log(f"  peaks carrying dELS: {lab.str.contains('dELS').mean():.1%}")

    log("coaccessibility")
    pg.tl.coaccessibility(atac, genome=cfg["genome"], mode="metacells",
                          metacell_k=cfg["metacell_k"], max_metacells=cfg["max_metacells"],
                          n_jobs=cfg["n_jobs"], seed=SEED)

    # CIRCE builds local links only: verify the matrix is aligned with .var before use.
    # The matrix is symmetric, so count unordered pairs from the strict upper triangle;
    # a pair is "near" when on the same chromosome with centres within 500 kb.
    u = triu(atac.varp["atac_network"], k=1).tocoo()
    chrom = atac.var["chrom"].to_numpy()
    centre = (atac.var["chromStart"].to_numpy() + atac.var["chromEnd"].to_numpy()) // 2
    same_chrom = chrom[u.row] == chrom[u.col]
    dist = np.abs(centre[u.row] - centre[u.col])
    near = same_chrom & (dist <= 500_000)
    log(f"links on same chromosome within 500 kb: {near.mean():.2%}")
    assert near.mean() > 0.99, "co-accessibility matrix is not aligned with atac.var"
    n_self = int((atac.varp["atac_network"].diagonal() != 0).sum())
    log(f"co-accessible pairs: {u.nnz}, positive: {int((u.data > 0).sum())} "
        f"(excluding {n_self} self-links on the diagonal)")

    atac.uns["greta_coaccess"] = {
        "metacell_k": str(cfg["metacell_k"]), "max_metacells": str(cfg["max_metacells"]),
        "n_jobs": str(cfg["n_jobs"]), "seed": str(SEED)}
    atac.write_h5ad(os.path.join(out, "atac_annot.h5ad"))

    style()
    save_fig(fig_ccre_coaccess(atac, cfg), out, "ccre_coaccess.png")


def fig_ccre_coaccess(atac: ad.AnnData, cfg: dict):
    """
    Build the cCRE / co-accessibility figure from an annotated peak object.

    The label vocabulary is read from the data rather than hard-coded: the
    registries differ (SCREEN V4 writes ``CA-CTCF`` and ``CA-H3K4me3`` where V3
    wrote ``CTCF-only`` and ``DNase-H3K4me3``), and a hard-coded list silently
    renders absent classes as 0%.

    Parameters
    ----------
    atac
        Output of `stage_annotate` --- needs ``var['cCRE_label']`` and
        ``varp['atac_network']``.
    cfg
        Configuration dictionary. Uses `"distal_distance_max"`.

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
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=6)
    ax.margins(x=0.18)
    panel_letter(ax, "a")

    ax = axes[1]
    pos = u.data > 0
    ax.hist(dist[pos] / 1e3, bins=60, color=FOCAL)
    ax.axvline(cfg["distal_distance_max"] / 1e3, color=ACCENT, lw=0.9, ls="--")
    ax.set_xlabel("distance between peak centres (kb)")
    ax.set_ylabel("positive links")
    panel_letter(ax, "b")
    return fig


def stage_gagam(cfg: dict) -> None:
    """
    Compute promoter (P) and distal (D) gene activity with pygagam.

    ``P, D = log1p(raw / size_factor)``. ``.X`` is
    ``log1p(P_raw/s) + log1p(D_raw/s)``, a plotting convenience, *not*
    ``log1p((P_raw + D_raw)/s)``: GRETA uses P and D as separate channels.

    Parameters
    ----------
    cfg
        Configuration dictionary. Uses `"gtf"`, `"chr2acc"`,
        `"tss_buffer_bp"`, `"distal_distance_max"` and `"coaccess_threshold"`.

    Returns
    -------
    Nothing. Writes ``out/promoter_pairs.csv`` and ``out/gagam_PDA.h5ad``, a
    cells x genes AnnData with

    `.X`
        ``layers['P'] + layers['D']`` (see the caveat above).
    `.layers['P']`, `.layers['D']`
        Promoter and distal activity, size-factor normalised and ``log1p``-ed.
    `.obs['size_factor']`
        Cell size factor.
    `.var['n_cells_P']`, `.var['n_cells_D']`, `.var['has_enhancer_link']`
        Per-gene detection counts and whether any distal link exists.

    and the figure ``out/gagam_summary.png``.
    """
    import pygagam as pg

    out = cfg["out"]
    atac = read_h5ad(out, "atac_annot.h5ad")
    for key in ("gtf", "chr2acc"):
        if not os.path.exists(cfg[key]):
            raise FileNotFoundError(f"{cfg[key]} is missing")

    genome = pg.pp.load_genome(cfg["gtf"], cfg["chr2acc"], name=cfg["genome"])
    # only chromosomes in chr2acc (chr1-19, X, Y --- no MT, so mt- genes are absent)
    log(f"genes in genome: {len(genome.genes)}")

    pairs = pg.tl.identify_promoter_peaks(atac, genome, tss_buffer_bp=cfg["tss_buffer_bp"])
    pairs.to_csv(os.path.join(out, "promoter_pairs.csv"), index=False)
    log(f"promoter pairs: {len(pairs)}  genes: {pairs.gene.nunique()}  "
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
    log(f"genes without any distal link: {int((d_idx < 0).sum())}")

    s = atac.obs["n_peaks_acc"].to_numpy(dtype=np.float64)
    s = s / np.median(s)
    Sinv = diags(1.0 / s)
    P, D = (Sinv @ P_raw).tocsr(), (Sinv @ D_raw).tocsr()
    for name, M in (("P", P), ("D", D)):
        assert M.nnz == 0 or M.data.min() >= 0, f"{name} has negative activities; log1p undefined"
    P, D = (sc.pp.log1p(M, copy=True) for M in (P, D))

    res = ad.AnnData(X=P + D, obs=atac.obs.copy(), var=pd.DataFrame(index=genes))
    res.obs["size_factor"] = s
    res.layers.update(P=P, D=D)
    res.var["n_cells_P"] = np.asarray((P_raw > 0).sum(0)).ravel()
    res.var["n_cells_D"] = np.asarray((D_raw > 0).sum(0)).ravel()
    res.var["has_enhancer_link"] = res.var["n_cells_D"] > 0
    res.uns["greta_gagam"] = {k: str(v) for k, v in cfg.items() if k not in _NOT_PARAMS}
    path = os.path.join(out, "gagam_PDA.h5ad")
    res.write_h5ad(path)
    log(f"wrote {path}  {res.shape}")

    v = res.var
    log(f"genes: {res.n_vars}")
    log(f"  with >= 1 enhancer link      : {v['has_enhancer_link'].mean():.1%}")
    log(f"  D non-zero in >= 5% of cells : {(v['n_cells_D'] >= 0.05 * res.n_obs).mean():.1%}")
    log(f"  P non-zero in >= 5% of cells : {(v['n_cells_P'] >= 0.05 * res.n_obs).mean():.1%}")
    log(f"  density: P {P.nnz / (res.n_obs * res.n_vars):.1%}, "
        f"D {D.nnz / (res.n_obs * res.n_vars):.1%}")

    style()
    save_fig(fig_gagam_summary(res), out, "gagam_summary.png")


def fig_gagam_summary(res: ad.AnnData):
    """
    Build the GAGAM activity figure from the P/D object written by `stage_gagam`.

    Returns the :class:`~matplotlib.figure.Figure`; the caller saves it.
    """
    v = res.var
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    rp = 100.0 * v["n_cells_P"].to_numpy() / res.n_obs
    rd = 100.0 * v["n_cells_D"].to_numpy() / res.n_obs
    bins = np.linspace(0, 100, 51)
    ax.hist(rp, bins=bins, color=ACCENT, alpha=0.75, label="promoter (P)")
    ax.hist(rd, bins=bins, color=FOCAL, alpha=0.75, label="distal (D)")
    ax.set_yscale("log")
    ax.set_xlabel("cells with non-zero activity (%)"), ax.set_ylabel("genes")
    ax.set_title(f"median per-gene coverage: P {np.median(rp):.0f}%, D {np.median(rd):.0f}%")
    ax.legend(loc="upper right")
    panel_letter(ax, "a")

    ax = axes[1]
    mp = np.asarray(res.layers["P"].mean(0)).ravel()
    mdl = np.asarray(res.layers["D"].mean(0)).ravel()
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
    panel_letter(ax, "b")
    return fig


def stage_markers(cfg: dict) -> None:
    """
    Check the transferred cell-type labels against canonical markers.

    Labels are treated as hypotheses: each label should score highest on its
    own marker group, and any label scoring highest on another group is a label
    to distrust, not a result to carry forward.

    Parameters
    ----------
    cfg
        Configuration dictionary. Uses `"marker_genes"` and `"clusters"`.

    Returns
    -------
    Nothing. Writes ``out/marker_check.png`` and ``out/marker_scores.csv``
    (cell types x marker groups).
    """
    out = cfg["out"]
    rna = read_h5ad(out, "rna.h5ad")

    panel, absent = {}, {}
    for group, genes in cfg["marker_genes"].items():
        panel[group] = [g for g in genes if g in rna.var_names]
        missing = [g for g in genes if g not in rna.var_names]
        if missing:
            absent[group] = missing
    if absent:
        log(f"markers absent from the matrix, dropped from the panel: {absent}")
    panel = {g: v for g, v in panel.items() if v}

    present = set(rna.obs["celltype"].astype(str))
    order = ([c for c in cfg["clusters"] if c in present] if cfg["clusters"]
             else celltype_order(rna.obs))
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
    scores.to_csv(os.path.join(out, "marker_scores.csv"))
    log("marker-group score per cell type (mean scaled expression):\n"
        + scores.round(2).to_string())
    width = max(16, max(len(c) for c in order))
    for c in order:
        ranked = scores.loc[c].sort_values(ascending=False)
        log(f"  {c:{width}s} highest: {ranked.index[0]} ({ranked.iloc[0]:.2f}), "
            f"then {ranked.index[1]} ({ranked.iloc[1]:.2f})")

    style()
    dp = sc.pl.dotplot(rna, panel, groupby="celltype", categories_order=order,
                       standard_scale="var", show=False, return_fig=True)
    dp.style(cmap="viridis", dot_edge_color="black", dot_edge_lw=0.2, grid=True)
    dp.legend(colorbar_title="mean expression\nscaled per gene",
              size_title="fraction of cells\nexpressing (%)")
    path = os.path.join(out, "marker_check.png")
    dp.savefig(path)
    plt.close("all")
    log(f"wrote {path}")


def make_stages(load: Callable[[dict], None],
                rna: Callable[[dict], None]) -> dict[str, Callable[[dict], None]]:
    """Ordered stage table: dataset-specific `load` / `rna`, then the shared ones."""
    return {"load": load, "rna": rna, "atac": stage_atac,
            "annotate": stage_annotate, "gagam": stage_gagam,
            "markers": stage_markers}


def run(stages: dict, stage: str, cfg: dict) -> None:
    """
    Run one stage, or every stage in order.

    Parameters
    ----------
    stages
        Stage table (see `make_stages`).
    stage
        A key of `stages`, or ``"all"``.
    cfg
        Configuration dictionary; outputs go to ``cfg["out"]``.
    """
    np.random.seed(SEED)
    os.makedirs(cfg["out"], exist_ok=True)
    names = list(stages) if stage == "all" else [stage]
    for name in names:
        log(f"=== stage {name} ===")
        stages[name](cfg)
    log("done")
