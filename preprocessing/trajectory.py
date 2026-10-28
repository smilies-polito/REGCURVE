"""
Trajectory inference for the 10x E18 mouse brain multiome, and GRETA MuData assembly.

Consumes the outputs of ``preprocessing/10x_genomics.py`` (``rna.h5ad`` and
``gagam_PDA.h5ad``) and produces, for each of two independent trajectory-inference
tools, a pseudotime and a cells x terminal-states membership matrix W, then
assembles one MuData per tool in the layout ``obtain_matrices.py`` expects.

Two tools, deliberately with independent clocks:

* **Palantir** --- diffusion-map pseudotime plus branch probabilities. Its
  branch probabilities are ancestry-respecting by construction: a progenitor
  retains mass in every fate it can still reach, which is what GRETA's W
  contract requires.
* **CellRank 2** --- absorption probabilities from a Markov chain built on a
  ConnectivityKernel plus a PseudotimeKernel over scanpy's DPT. It is *not* fed
  Palantir's pseudotime: sharing a clock would make the two tools circular and
  destroy the invariance test they exist to support.

``VelocityKernel`` is unavailable --- ``rna.h5ad`` carries no spliced/unspliced
layers --- which is a real gap against MultiVelo's published analysis of this
same dataset.

===========  ===============================  =========================================
stage        reads                            writes
===========  ===============================  =========================================
``embed``    ``rna.h5ad``                     ``rna_embedded.h5ad``
``roots``    ``rna_embedded.h5ad``            ``roots.json``
``palantir`` ``rna_embedded.h5ad``, roots     ``pseudotime_palantir.csv``, ``membership_palantir.csv``
``cellrank`` ``rna_embedded.h5ad``, roots     ``pseudotime_cellrank.csv``, ``membership_cellrank.csv``
``contract`` both membership matrices         ``w_contract.csv``
``compare``  both tools' outputs              ``ti_comparison.csv``
``assemble`` ``rna.h5ad``, ``gagam_PDA.h5ad`` ``greta_input_<tool>.h5mu``
===========  ===============================  =========================================

Run (from greta/)::

    ./.venv/bin/python preprocessing/trajectory.py --stage all
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

SEED = 42

GRETA_HOME = os.getcwd()
OUT = os.path.join(GRETA_HOME, "output", "10x_genomics")

CFG = dict(
    rna=os.path.join(OUT, "rna.h5ad"),
    gagam=os.path.join(OUT, "gagam_PDA.h5ad"),
    # embedding
    n_top_genes=2000,
    n_pcs=50,
    neighbor_pcs=10,
    n_neighbors=15,
    dm_components=10,
    # root / terminal candidates (verified against the data by the `roots` stage)
    root_celltype="RG, Astro, OPC",
    terminal_celltypes=("Deeper Layer", "Upper Layer"),
    celltype_order=("RG, Astro, OPC", "IPC", "V-SVZ", "Deeper Layer", "Upper Layer"),
    progenitor_celltypes=("RG, Astro, OPC", "IPC"),
    root_markers=("Sox2", "Pax6", "Hes5", "Fabp7", "Slc1a3", "Mki67", "Top2a", "Ccnd2"),
    # palantir
    n_waypoints=500,
    # joblib's default loky backend spawns processes and calls
    # os.sysconf('SC_SEM_NSEMS_MAX'), which some sandboxes block; waypoint
    # propagation on 3.3k cells is fast enough serially. Raise on the cluster.
    palantir_n_jobs=-1,
    # cellrank
    kernel_weights=(0.8, 0.2),      # (connectivity, pseudotime)
    n_macrostates=6,
    gpcca_method="krylov",         
    cr_n_jobs=8,
    cr_backend="threading",
    cr_progress=False,
    use_petsc=False,
    # contract check
    one_hot_threshold=0.95,
    tools=("palantir", "cellrank"),
)

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#D55E00",
             "#0072B2", "#CC79A7", "#F0E442", "#000000"]
GREY = "#9A9A9A"
FOCAL = "#0072B2"
ACCENT = "#D55E00"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    _log(f"wrote {path}")
    return path

def _read(name: str) -> ad.AnnData:
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing")
    return ad.read_h5ad(path)

def _celltype_colors(cfg: dict = CFG) -> dict[str, str]:
    return {c: OKABE_ITO[i] for i, c in enumerate(cfg["celltype_order"])}


def _scatter_embedding(ax, adata, color, *, cmap="viridis", title="", key="X_umap",
                       categorical=False, cfg: dict = CFG, s=4):
    xy = adata.obsm[key]
    if categorical:
        cols = _celltype_colors(cfg)
        for c in cfg["celltype_order"]:
            m = (adata.obs["celltype"].astype(str) == c).to_numpy()
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], s=s, c=cols[c], linewidths=0,
                           label=f"{c} ({int(m.sum())})", rasterized=True)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3)
        im = None
    else:
        im = ax.scatter(xy[:, 0], xy[:, 1], s=s, c=color, cmap=cmap, linewidths=0,
                        rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title)
    return im

def _embed(cfg: dict = CFG) -> None:
    """
    Build the embedding both trajectory tools consume.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Nothing. Writes ``OUT/rna_embedded.h5ad`` with ``obsm['X_pca']``,
    ``obsm['X_diffmap']``, ``obsm['X_umap']`` and ``var['highly_variable']``,
    and the figure ``OUT/embedding.png``.
    """
    rna = _read("rna.h5ad")

    sc.pp.highly_variable_genes(rna, n_top_genes=cfg["n_top_genes"],
                                flavor="seurat_v3", layer="counts")
    _log(f"highly variable genes: {int(rna.var['highly_variable'].sum())}")

    sc.pp.pca(rna, n_comps=cfg["n_pcs"], use_highly_variable=True, random_state=SEED)
    var_ratio = rna.uns["pca"]["variance_ratio"]
    _log(f"PCA {cfg['n_pcs']} comps, cumulative variance explained "
         f"{var_ratio.sum():.1%}; PC1 {var_ratio[0]:.1%}")

    sc.pp.neighbors(rna, n_neighbors=cfg["n_neighbors"], n_pcs=cfg["neighbor_pcs"], random_state=SEED)
    sc.tl.diffmap(rna, n_comps=cfg["dm_components"], random_state=SEED)
    sc.tl.umap(rna, random_state=SEED)

    rna.uns["embedding"] = {k: str(cfg[k]) for k in
                                  ("n_top_genes", "n_pcs", "n_neighbors", "dm_components")}
    rna.write_h5ad(os.path.join(OUT, "rna_embedded.h5ad"))

    _style()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    _scatter_embedding(axes[0], rna, None, categorical=True, cfg=cfg,
                       title="UMAP, annotated cell types")
    _panel_letter(axes[0], "a")
    # diffusion components 1-2: DC0 is the trivial constant component
    dm = rna.obsm["X_diffmap"]
    cols = _celltype_colors(cfg)
    for c in cfg["celltype_order"]:
        m = (rna.obs["celltype"].astype(str) == c).to_numpy()
        if m.any():
            axes[1].scatter(dm[m, 1], dm[m, 2], s=4, c=cols[c], linewidths=0,
                            rasterized=True)
    axes[1].set_xlabel("DC1"), axes[1].set_ylabel("DC2")
    axes[1].set_xticks([]), axes[1].set_yticks([])
    axes[1].set_title("Diffusion Maps")
    _panel_letter(axes[1], "b")

    axes[2].plot(np.arange(1, len(var_ratio) + 1), 100 * var_ratio, marker="o", ms=2.5,
                 color=FOCAL, lw=0.8)
    axes[2].set_xlabel("principal component"), axes[2].set_ylabel("variance explained (%)")
    axes[2].margins(0.04)
    _panel_letter(axes[2], "c")
    _save_fig(fig, "embedding.png")


def _roots(cfg: dict = CFG) -> None:
    """
    Choose the root cell and the terminal states, and record the evidence.

    Three separable questions, answered by different means, because this dataset
    cannot answer all of them from the data alone:

    **How many terminal states?** Answered root-free and direction-free, by
    GPCCA macrostates on a :class:`~cellrank.kernels.ConnectivityKernel`.

    **Which way does time run?** *Not* answerable from this data. The
    connectivity transition matrix is symmetric --- CellRank's own
    documentation states it "cannot be used to learn about the direction of the
    biological process" --- there are no spliced/unspliced layers for a
    velocity kernel, and there is a single timepoint. CytoTRACE is the only
    root-free directional heuristic available and it is **excluded** here: its
    potency proxy is the number of genes detected per cell, which this dataset
    contradicts (see the printed table). Direction therefore comes from marker
    biology, and that is stated rather than disguised.

    **Which cell is the root?** The highest-scoring cell for
    ``cfg["root_markers"]`` among cells assigned to a radial-glia macrostate.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Nothing. Writes ``OUT/roots.json`` (root barcode, terminal barcodes,
    macrostate composition, CytoTRACE check) and the figure ``OUT/roots.png``.
    """
    import cellrank as cr

    rna = _read("rna_embedded.h5ad")
    ct = rna.obs["celltype"].astype(str)
    order = [c for c in cfg["celltype_order"] if c in set(ct)]

    # --- why CytoTRACE is not used: its potency proxy fails on this data ---
    med = rna.obs.groupby(ct, observed=True)["n_genes_by_counts"].median().reindex(order)
    rho = float(pd.Series(med.to_numpy()).corr(
        pd.Series(range(len(med))), method="spearman"))
    _log("CytoTRACE check --- median genes detected along the developmental order:")
    _log("  " + ", ".join(f"{c}={int(v)}" for c, v in med.items()))
    _log(f"  Spearman(developmental rank, genes detected) = {rho:+.3f} "
         f"(CytoTRACE assumes strongly negative)")

    # --- how many terminal states? root-free, direction-free ---
    ck = cr.kernels.ConnectivityKernel(rna).compute_transition_matrix()
    g = cr.estimators.GPCCA(ck)
    g.compute_schur(n_components=20, method=cfg["gpcca_method"])
    scan = {}
    for n in range(2, cfg["n_macrostates"] + 1):
        g.compute_macrostates(n_states=n, cluster_key="celltype")
        names = [s for s in g.macrostates.cat.categories]
        scan[n] = names
        _log(f"  n_states={n}: {names}")
    g.compute_macrostates(n_states=4, cluster_key="celltype")
    ms = g.macrostates.astype(str)
    composition = pd.crosstab(ms, ct)
    _log("macrostate x cell type (n_states=4):\n" + composition.to_string())

    # --- root and terminal cells, taken from the macrostates ---
    sc.tl.score_genes(rna, [m for m in cfg["root_markers"] if m in rna.var_names],
                      score_name="root_score", random_state=SEED)
    rg_states = [s for s in composition.index if s.startswith(cfg["root_celltype"])]
    in_rg = ms.isin(rg_states).to_numpy()
    if not in_rg.any():
        raise RuntimeError(f"no macrostate matched root cell type {cfg['root_celltype']!r}")
    root = str(rna.obs_names[in_rg][np.argmax(rna.obs["root_score"].to_numpy()[in_rg])])

    terminals: dict[str, str] = {}
    for name in cfg["terminal_celltypes"]:
        states = [s for s in composition.index if s.startswith(name)]
        if not states:
            _log(f"  WARNING: {name!r} is not a macrostate --- not a supported terminal state")
            continue
        m = ms.isin(states).to_numpy()
        # most representative cell = highest membership in its own macrostate
        mem = g.macrostates_memberships
        col = [i for i, c in enumerate(mem.names) if c in states][0]
        vals = np.asarray(mem.X)[:, col]
        terminals[name] = str(rna.obs_names[m][np.argmax(vals[m])])
    _log(f"root cell     : {root}  ({ct.loc[root]})")
    for k, v in terminals.items():
        _log(f"terminal cell : {v}  ({k})")

    payload = dict(root=root, terminals=terminals,
                   macrostate_scan={str(k): v for k, v in scan.items()},
                   composition=composition.to_dict(),
                   cytotrace_median_genes={c: int(v) for c, v in med.items()},
                   cytotrace_spearman=rho,
                   n_terminal_states=len(terminals))
    with open(os.path.join(OUT, "roots.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    _log(f"wrote {os.path.join(OUT, 'roots.json')}")

    # --- figure ---
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1))
    xy = rna.obsm["X_umap"]
    ax = axes[0]
    # Only ~30 cells per macrostate are assigned (compute_macrostates n_cells=30); the
    # rest are 'nan' and are background, never a coloured series of their own.
    states = [s for s in composition.index if s != "nan"]
    ax.scatter(xy[:, 0], xy[:, 1], s=3, c=GREY, linewidths=0, alpha=0.5, rasterized=True,
               label=f"unassigned ({int((ms == 'nan').sum())})")
    pal = dict(zip(states, OKABE_ITO))
    for s in states:
        m = (ms == s).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=26, c=pal[s], linewidths=0.3, edgecolors="black",
                   label=f"{s} ({int(m.sum())})")
    ri = list(rna.obs_names).index(root)
    ax.scatter(*xy[ri], s=90, marker="*", facecolor="none", edgecolor="black", linewidths=1.0)
    ax.annotate("root", xy[ri], xytext=(12, 10), textcoords="offset points", fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    for k, v in terminals.items():
        i = list(rna.obs_names).index(v)
        ax.scatter(*xy[i], s=70, marker="X", facecolor="none", edgecolor="black", linewidths=1.0)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"{len(states)} metastable sets; {len(terminals)} usable as terminal")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.4)
    _panel_letter(ax, "a")

    ax = axes[1]
    bars = ax.bar(np.arange(len(med)), med.to_numpy(), color=FOCAL)
    ax.set_xticks(np.arange(len(med)), med.index, rotation=55, ha="right")
    ax.set_ylabel("median genes detected")
    ax.set_title(f"CytoTRACE premise fails here (rho = {rho:+.2f})")
    ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=6)
    ax.margins(y=0.14)
    _panel_letter(ax, "b")

    ax = axes[2]
    im = _scatter_embedding(ax, rna, rna.obs["root_score"].to_numpy(), cmap="magma",
                            title="progenitor marker score")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _panel_letter(ax, "c")
    _save_fig(fig, "roots.png")


def _read_roots() -> dict:
    """Read ``OUT/roots.json``, written by the `roots` stage."""
    path = os.path.join(OUT, "roots.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing --- run the roots stage first")
    with open(path) as fh:
        return json.load(fh)


def _write_tables(tool: str, pseudotime: pd.Series, membership: pd.DataFrame) -> None:
    """
    Write a tool's pseudotime and membership in the formats GRETA reads.

    ``obtain_matrices._read_tables`` reads the pseudotime with ``header=None``
    and the membership with ``header=0``, both comma-separated and indexed by
    barcode, so the two files are written with different header conventions on
    purpose.

    Parameters
    ----------
    tool
        Tool name, used in the filenames.
    pseudotime
        Pseudotime per cell, indexed by barcode.
    membership
        Cells x terminal states membership matrix, indexed by barcode.
    """
    assert pseudotime.index.equals(membership.index), "pseudotime and membership disagree"
    assert pseudotime.notna().all(), "pseudotime has missing values"
    assert membership.notna().all().all(), "membership has missing values"
    p = os.path.join(OUT, f"pseudotime_{tool}.csv")
    m = os.path.join(OUT, f"membership_{tool}.csv")
    pseudotime.to_csv(p, header=False)          # header=None on read
    membership.to_csv(m)                        # header=0 on read
    _log(f"wrote {p} and {m}  ({membership.shape[0]} cells x "
         f"{membership.shape[1]} lineages)")


def _fig_ti(rna, pseudotime, membership, entropy, tool: str, cfg: dict = CFG):
    """Build the per-tool pseudotime / fate-probability figure."""
    n = membership.shape[1]
    fig, axes = plt.subplots(1, n + 2, figsize=(3.2 * (n + 2), 3.0))
    im = _scatter_embedding(axes[0], rna, pseudotime.to_numpy(), cmap="viridis",
                            title=f"{tool} pseudotime")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    _panel_letter(axes[0], "a")
    for i, lin in enumerate(membership.columns):
        im = _scatter_embedding(axes[i + 1], rna, membership[lin].to_numpy(),
                                cmap="magma", title=f"fate probability: {lin}")
        fig.colorbar(im, ax=axes[i + 1], fraction=0.046)
        _panel_letter(axes[i + 1], "bcdefg"[i])
    im = _scatter_embedding(axes[-1], rna, entropy.to_numpy(), cmap="cividis",
                            title="fate entropy (high = undecided)")
    fig.colorbar(im, ax=axes[-1], fraction=0.046)
    _panel_letter(axes[-1], "bcdefg"[n])
    return fig


def _palantir(cfg: dict = CFG) -> None:
    """
    Run Palantir: diffusion-map pseudotime and branch probabilities.

    Palantir builds its own diffusion maps on ``obsm['X_pca']`` and a
    multiscale space from them, then propagates from the root cell to produce a
    pseudotime and, per terminal state, a branch probability. Those branch
    probabilities are the W GRETA consumes: a progenitor retains mass in every
    fate it can still reach, which is the ancestry-indicator property the
    contract requires.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"dm_components"`,
        `"n_neighbors"` and `"n_waypoints"`.

    Returns
    -------
    Nothing. Writes ``OUT/pseudotime_palantir.csv``,
    ``OUT/membership_palantir.csv`` and the figure ``OUT/ti_palantir.png``.
    """
    import palantir

    rna = _read("rna_embedded.h5ad")
    roots = _read_roots()
    root, terminals = roots["root"], roots["terminals"]
    _log(f"root {root}, terminals {terminals}")

    palantir.utils.run_diffusion_maps(rna, n_components=cfg["dm_components"],
                                      knn=cfg["n_neighbors"], pca_key="X_pca", seed=SEED)
    palantir.utils.determine_multiscale_space(rna)
    _log(f"multiscale space: {rna.obsm['DM_EigenVectors_multiscaled'].shape}")

    # terminal_states as a Series maps barcode -> lineage name
    ts = pd.Series({bc: name for name, bc in terminals.items()})
    palantir.core.run_palantir(
        rna, early_cell=root, terminal_states=ts,
        num_waypoints=cfg["n_waypoints"], n_jobs=cfg["palantir_n_jobs"], seed=SEED)

    pseudotime = pd.Series(rna.obs["palantir_pseudotime"], index=rna.obs_names)
    entropy = pd.Series(rna.obs["palantir_entropy"], index=rna.obs_names)
    fp = rna.obsm["palantir_fate_probabilities"]
    membership = (fp.copy() if isinstance(fp, pd.DataFrame)
                  else pd.DataFrame(np.asarray(fp), index=rna.obs_names,
                                    columns=list(terminals)))
    membership.index = rna.obs_names
    _log(f"pseudotime range {pseudotime.min():.3f}-{pseudotime.max():.3f}; "
         f"lineages {list(membership.columns)}")
    _log("mean fate probability per cell type:\n"
         + membership.groupby(rna.obs["celltype"].astype(str).to_numpy(),
                              observed=True).mean().round(3).to_string())
    _write_tables("palantir", pseudotime, membership)

    _style()
    _save_fig(_fig_ti(rna, pseudotime, membership, entropy, "Palantir", cfg),
              "ti_palantir.png")


def _cellrank(cfg: dict = CFG) -> None:
    """
    Run CellRank 2 with a clock independent of Palantir's.

    The Markov chain combines a :class:`~cellrank.kernels.ConnectivityKernel`
    with a :class:`~cellrank.kernels.PseudotimeKernel` built on scanpy's DPT,
    **not** on Palantir's pseudotime: sharing a clock would make the two tools
    circular and void the invariance test they exist to support. Fate
    probabilities are absorption probabilities of that chain towards the
    terminal states chosen by the `roots` stage.

    ``VelocityKernel`` is unavailable because ``rna.h5ad`` carries no
    spliced/unspliced layers, so the directional information comes from DPT
    alone.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"kernel_weights"`,
        `"n_macrostates"`, `"gpcca_method"` and `"use_petsc"`.

    Returns
    -------
    Nothing. Writes ``OUT/pseudotime_cellrank.csv``,
    ``OUT/membership_cellrank.csv`` and the figure ``OUT/ti_cellrank.png``.
    """
    import cellrank as cr

    rna = _read("rna_embedded.h5ad")
    roots = _read_roots()
    root, terminals = roots["root"], roots["terminals"]

    _log("VelocityKernel unavailable (no spliced/unspliced layers); "
         "direction comes from DPT")
    rna.uns["iroot"] = int(list(rna.obs_names).index(root))
    sc.tl.dpt(rna)
    pseudotime = pd.Series(rna.obs["dpt_pseudotime"], index=rna.obs_names)
    finite = np.isfinite(pseudotime.to_numpy())
    _log(f"DPT pseudotime range {np.nanmin(pseudotime[finite]):.3f}-"
         f"{np.nanmax(pseudotime[finite]):.3f}; non-finite cells {int((~finite).sum())}")
    if (~finite).any():   # cells unreachable from the root would poison the kernel
        raise RuntimeError(f"{int((~finite).sum())} cells have non-finite DPT pseudotime")

    wc, wp = cfg["kernel_weights"]
    ck = cr.kernels.ConnectivityKernel(rna).compute_transition_matrix()
    pk = cr.kernels.PseudotimeKernel(rna, time_key="dpt_pseudotime")\
        .compute_transition_matrix(n_jobs=cfg["cr_n_jobs"], backend=cfg["cr_backend"],
                                   show_progress_bar=cfg["cr_progress"])
    kernel = wc * ck + wp * pk
    _log(f"kernel = {wc} * ConnectivityKernel + {wp} * PseudotimeKernel(DPT)")

    g = cr.estimators.GPCCA(kernel)
    g.compute_schur(n_components=20, method=cfg["gpcca_method"])
    g.compute_macrostates(n_states=cfg["n_macrostates"], cluster_key="celltype")
    _log(f"macrostates: {list(g.macrostates.cat.categories)}")
    # terminal states are the cell types the roots stage found to be metastable
    states = [s for s in g.macrostates.cat.categories
              if any(s.startswith(t) for t in terminals)]
    g.set_terminal_states(states)
    _log(f"terminal states set to {states}")
    g.compute_fate_probabilities(use_petsc=cfg["use_petsc"], n_jobs=cfg["cr_n_jobs"],
                                 backend=cfg["cr_backend"],
                                 show_progress_bar=cfg["cr_progress"])

    fp = g.fate_probabilities
    membership = pd.DataFrame(np.asarray(fp.X), index=rna.obs_names, columns=list(fp.names))
    # collapse any macrostate suffixes (Upper Layer_1 etc) back to the lineage name
    membership.columns = [c.split("_")[0] for c in membership.columns]
    membership = membership.T.groupby(level=0).sum().T
    ent = -(membership.clip(lower=1e-12) * np.log(membership.clip(lower=1e-12))).sum(axis=1)
    _log(f"lineages {list(membership.columns)}")
    _log("mean fate probability per cell type:\n"
         + membership.groupby(rna.obs["celltype"].astype(str).to_numpy(),
                              observed=True).mean().round(3).to_string())
    _write_tables("cellrank", pseudotime, membership)

    _style()
    _save_fig(_fig_ti(rna, pseudotime, membership, ent, "CellRank 2 (DPT clock)", cfg),
              "ti_cellrank.png")


def _read_tool(tool: str) -> tuple[pd.Series, pd.DataFrame]:
    """Read a tool's pseudotime and membership back from ``OUT``."""
    p = pd.read_csv(os.path.join(OUT, f"pseudotime_{tool}.csv"),
                    index_col=0, header=None).iloc[:, 0]
    m = pd.read_csv(os.path.join(OUT, f"membership_{tool}.csv"), index_col=0, header=0)
    p.index, m.index = p.index.astype(str), m.index.astype(str)
    return p, m


def _contract(cfg: dict = CFG) -> None:
    """
    Test both membership matrices against GRETA's W contract.

    The contract is that W is an ancestry / path indicator, not a partition: a
    progenitor must retain mass in every terminal state it can still reach. Two
    distinct ways to fail it are measured here, because the two tools fail in
    opposite directions:

    * **over-commitment** --- rows that are effectively one-hot
      (``max > one_hot_threshold``), especially in the progenitor trunk. This
      puts the shared progenitor segment into one lineage only and breaks
      cross-lineage comparability of early portrait segments.
    * **under-commitment** --- rows close to uniform, where the effective number
      of lineages ``exp(H)`` approaches the number of terminal states even at
      the terminal cell types. Such a W is contract-compliant but carries
      almost no lineage information, so GRETA's per-lineage weighted smoothers
      would barely differ between lineages.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"tools"`,
        `"one_hot_threshold"` and `"progenitor_celltypes"`.

    Returns
    -------
    Nothing. Writes ``OUT/w_contract.csv`` and the figure ``OUT/w_contract.png``.
    """
    rna = _read("rna_embedded.h5ad")
    ct = rna.obs["celltype"].astype(str)
    order = [c for c in cfg["celltype_order"] if c in set(ct)]
    rows, per_cell = [], {}

    for tool in cfg["tools"]:
        _, W = _read_tool(tool)
        W = W.loc[rna.obs_names]
        n_lin = W.shape[1]
        p = W.to_numpy(dtype=float)
        rowmax = p.max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -(np.where(p > 0, p * np.log(p), 0.0)).sum(axis=1)
        eff = np.exp(H)                      # effective number of lineages, 1..n_lin
        per_cell[tool] = pd.DataFrame({"rowmax": rowmax, "eff": eff}, index=W.index)
        for c in order:
            m = (ct == c).to_numpy()
            rows.append(dict(
                tool=tool, celltype=c, n_cells=int(m.sum()),
                mean_rowmax=float(rowmax[m].mean()),
                frac_one_hot=float((rowmax[m] > cfg["one_hot_threshold"]).mean()),
                mean_eff_lineages=float(eff[m].mean()),
                min_mean_membership=float(p[m].mean(axis=0).min()),
                **{f"mean_{lin}": float(p[m, i].mean())
                   for i, lin in enumerate(W.columns)}))
        prog = ct.isin(cfg["progenitor_celltypes"]).to_numpy()
        _log(f"{tool}: progenitor trunk ({int(prog.sum())} cells) "
             f"mean effective lineages {eff[prog].mean():.3f} of {n_lin}, "
             f"one-hot fraction {float((rowmax[prog] > cfg['one_hot_threshold']).mean()):.1%}, "
             f"smallest mean membership {p[prog].mean(axis=0).min():.3f}")

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "w_contract.csv"), index=False)
    _log(f"wrote {os.path.join(OUT, 'w_contract.csv')}")
    _log("\n" + tab.round(3).to_string(index=False))

    _style()
    fig, axes = plt.subplots(1, len(cfg["tools"]), figsize=(5.0 * len(cfg["tools"]), 3.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, tool in zip(axes, cfg["tools"]):
        df = per_cell[tool]
        data = [df.loc[(ct == c).to_numpy(), "eff"].to_numpy() for c in order]
        parts = ax.violinplot(data, positions=np.arange(len(order)), widths=0.85,
                              showextrema=False, showmedians=True)
        for b in parts["bodies"]:
            b.set_facecolor(FOCAL), b.set_alpha(0.55), b.set_edgecolor("none")
        parts["cmedians"].set_color("black"), parts["cmedians"].set_linewidth(0.9)
        n_lin = len(_read_tool(tool)[1].columns)
        ax.axhline(n_lin, color=ACCENT, lw=0.9, ls="--")
        ax.axhline(1.0, color="black", lw=0.9, ls=":")
        ax.set_xticks(np.arange(len(order)), order, rotation=55, ha="right")
        ax.set_ylabel("effective number of lineages exp(H)")
        sub = tab[tab.tool == tool].set_index("celltype")
        prog = [c for c in cfg["progenitor_celltypes"] if c in sub.index]
        ax.set_title(f"{tool}: trunk exp(H) = "
                     f"{sub.loc[prog, 'mean_eff_lineages'].mean():.2f} of {n_lin}")
        ax.text(0.02, 0.04, f"dashed = uniform ({n_lin}), dotted = one-hot (1)",
                transform=ax.transAxes, va="bottom", fontsize=6.5)
        _panel_letter(ax, "ab"[list(cfg["tools"]).index(tool)])
    _save_fig(fig, "w_contract.png")


def _compare(cfg: dict = CFG) -> None:
    """
    Quantify how far the two tools agree.

    This is the measurement the E7 invariance test rests on. A clock that
    survives reparametrisation should give the same *ordering*, so pseudotimes
    are compared by Spearman correlation rather than by value, overall and
    within each cell type --- a high global correlation can hide disagreement
    inside a cluster, which is exactly where portrait segments live. Fate
    probabilities are compared per terminal state, and the hard assignment
    (argmax) is compared as the fraction of cells on which the two tools agree.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"tools"`.

    Returns
    -------
    Nothing. Writes ``OUT/ti_comparison.csv`` and the figure
    ``OUT/ti_comparison.png``.
    """
    rna = _read("rna_embedded.h5ad")
    ct = rna.obs["celltype"].astype(str)
    order = [c for c in cfg["celltype_order"] if c in set(ct)]
    a, b = cfg["tools"]
    pa, Wa = _read_tool(a)
    pb, Wb = _read_tool(b)
    pa, pb = pa.loc[rna.obs_names], pb.loc[rna.obs_names]
    lineages = [l for l in Wa.columns if l in Wb.columns]
    Wa, Wb = Wa.loc[rna.obs_names, lineages], Wb.loc[rna.obs_names, lineages]
    _log(f"comparing {a} vs {b} on {len(lineages)} shared lineages: {lineages}")

    rows = [dict(scope="all cells", n_cells=int(len(pa)),
                 pseudotime_spearman=float(pa.corr(pb, method="spearman")),
                 **{f"fate_pearson_{l}": float(Wa[l].corr(Wb[l])) for l in lineages},
                 argmax_agreement=float((Wa.to_numpy().argmax(1)
                                         == Wb.to_numpy().argmax(1)).mean()))]
    for c in order:
        m = (ct == c).to_numpy()
        rows.append(dict(scope=c, n_cells=int(m.sum()),
                         pseudotime_spearman=float(pa[m].corr(pb[m], method="spearman")),
                         **{f"fate_pearson_{l}": float(Wa.loc[m, l].corr(Wb.loc[m, l]))
                            for l in lineages},
                         argmax_agreement=float((Wa[m].to_numpy().argmax(1)
                                                 == Wb[m].to_numpy().argmax(1)).mean())))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "ti_comparison.csv"), index=False)
    _log(f"wrote {os.path.join(OUT, 'ti_comparison.csv')}")
    _log("\n" + tab.round(3).to_string(index=False))

    _style()
    fig, axes = plt.subplots(1, len(lineages) + 1,
                             figsize=(3.4 * (len(lineages) + 1), 3.2))
    ax = axes[0]
    cols = _celltype_colors(cfg)
    for c in order:
        m = (ct == c).to_numpy()
        ax.scatter(pa[m], pb[m], s=4, c=cols[c], linewidths=0, label=c, rasterized=True)
    rho = float(pa.corr(pb, method="spearman"))
    ax.set_xlabel(f"{a} pseudotime"), ax.set_ylabel(f"{b} pseudotime")
    ax.set_title(f"clocks agree on order (Spearman {rho:.2f})" if rho > 0.8
                 else f"clocks disagree (Spearman {rho:.2f})")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3)
    ax.margins(0.04)
    _panel_letter(ax, "a")
    for i, l in enumerate(lineages):
        ax = axes[i + 1]
        for c in order:
            m = (ct == c).to_numpy()
            ax.scatter(Wa.loc[m, l], Wb.loc[m, l], s=4, c=cols[c], linewidths=0,
                       rasterized=True)
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
        r = float(Wa[l].corr(Wb[l]))
        ax.set_xlabel(f"{a}"), ax.set_ylabel(f"{b}")
        ax.set_title(f"fate probability: {l} (r = {r:.2f})")
        ax.set_xlim(-0.02, 1.02), ax.set_ylim(-0.02, 1.02)
        _panel_letter(ax, "bcdefg"[i])
    _save_fig(fig, "ti_comparison.png")


def _terminal_state_colors(lineages, cfg: dict = CFG) -> dict[str, str]:
    """
    Assign a colourblind-safe colour to each terminal state.

    Colours are keyed to the canonical order in ``cfg["terminal_celltypes"]``,
    not to the order the tool happened to return its columns in. The two tools
    return their lineages in different orders, so zipping against the column
    order would give the same lineage a different colour in each tool's MuData
    and make side-by-side figures mutually misleading.

    Parameters
    ----------
    lineages
        Terminal-state names; must be unique.
    cfg
        Configuration dictionary (see `CFG`). Uses `"terminal_celltypes"`.

    Returns
    -------
    Mapping from terminal-state name to hex colour.
    """
    lineages = [str(l) for l in lineages]
    if len(set(lineages)) != len(lineages):
        raise ValueError(f"terminal states are not unique: {lineages}")
    if len(lineages) > len(OKABE_ITO):
        raise ValueError(f"{len(lineages)} terminal states, only "
                         f"{len(OKABE_ITO)} distinct colours available")
    canonical = [str(c) for c in cfg["terminal_celltypes"]]
    canonical += [l for l in lineages if l not in canonical]
    return {l: OKABE_ITO[canonical.index(l)] for l in lineages}


def _assemble(cfg: dict = CFG) -> None:
    """
    Build one GRETA input MuData per trajectory-inference tool.

    Follows ``obtain_matrices._assemble``'s layout, adapted to what
    ``10x_genomics.py`` now produces: the modalities are ``R`` (log-normalised
    expression), ``P`` (promoter activity) and ``D`` (distal activity). There is
    no ``A`` modality --- it was removed --- and no ``layers['raw']``, because
    ``P_raw``/``D_raw`` are no longer written to ``gagam_PDA.h5ad``. The GAGAM
    object's ``.X`` is deliberately **not** read: since the A removal it holds
    ``log1p(P) + log1p(D)``, which is not a total activity.

    Each file is self-contained, so either can be handed to
    ``run_experiment.py`` on its own.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses `"tools"`.

    Returns
    -------
    Nothing. Writes ``OUT/greta_input_<tool>.h5mu`` for each tool.
    """
    import mudata as md
    from scipy.sparse import csr_matrix, issparse

    rna_full = _read("rna.h5ad")
    emb = _read("rna_embedded.h5ad")
    gag = _read("gagam_PDA.h5ad")
    genes = pd.Index(sorted(set(rna_full.var_names.astype(str))
                            & set(gag.var_names.astype(str))))
    _log(f"genes: RNA {rna_full.n_vars}, GAGAM {gag.n_vars}, shared {len(genes)}")
    if len(genes) == 0:
        raise ValueError("expression and GAGAM share no gene names")

    for tool in cfg["tools"]:
        ptime, W = _read_tool(tool)
        cells = rna_full.obs_names.astype(str)
        for name, idx in (("GAGAM", gag.obs_names.astype(str)),
                          ("embedding", emb.obs_names.astype(str)),
                          ("pseudotime", ptime.index), ("membership", W.index)):
            missing = ~cells.isin(idx)
            if missing.any():
                _log(f"  {tool}/{name}: dropping {int(missing.sum())} cells absent there")
            cells = cells[~missing]

        r = rna_full[cells, genes]
        g = gag[cells, genes]
        mods = {"R": ad.AnnData(X=(r.X.tocsr() if issparse(r.X) else csr_matrix(r.X)),
                                obs=r.obs.copy(), var=r.var.copy())}
        for key in ("P", "D"):
            mods[key] = ad.AnnData(X=csr_matrix(g.layers[key]), obs=g.obs.copy(),
                                   var=g.var.copy())

        mdata = md.MuData(mods)
        names = mdata.obs_names
        pt = ptime.loc[names].to_numpy(dtype=np.float64)
        wm = W.loc[names].astype(np.float64)
        if not np.isfinite(pt).all():
            raise ValueError(f"{tool}: pseudotime has non-finite values")
        if wm.isna().any().any():
            raise ValueError(f"{tool}: membership has missing values")
        mdata.obs["pseudotime"] = pt
        mdata.obs["celltype"] = r.obs["celltype"].loc[names].to_numpy()
        mdata.obsm["membership"] = wm
        mdata.obsm["X_umap"] = np.asarray(emb[names].obsm["X_umap"], dtype=np.float64)
        mdata.uns["lineages"] = list(wm.columns.astype(str))
        mdata.uns["terminal_states"] = _terminal_state_colors(wm.columns, cfg)
        mdata.uns["greta_gagam"] = dict(gag.uns.get("greta_gagam", {}))
        mdata.uns["greta_transform"] = str(gag.uns.get(
            "greta_transform", "P, D = log1p(raw / size_factor)"))
        mdata.uns["greta_ti"] = {"tool": tool, "root": _read_roots()["root"],
                                 "terminals": _read_roots()["terminals"]}

        path = os.path.join(OUT, f"greta_input_{tool}.h5mu")
        mdata.write(path)
        _log(f"wrote {path}")
        for k, v in mdata.mod.items():
            _log(f"  mod[{k}] {v.shape}")
        _log(f"  obs['pseudotime'] range {pt.min():.3f}-{pt.max():.3f}; "
             f"lineages {mdata.uns['lineages']}")


STAGES = {"embed": _embed, "roots": _roots, "palantir": _palantir,
          "cellrank": _cellrank, "contract": _contract, "compare": _compare,
          "assemble": _assemble}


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
    for name in (list(STAGES) if stage == "all" else [stage]):
        _log(f"=== stage {name} ===")
        STAGES[name](cfg)
    _log(f"done; peak RSS {_peak_rss_gb():.1f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--stage", default="all", choices=list(STAGES) + ["all"])
    parser.add_argument("--out", type=str, default=None,
                        help=f"output folder (default: {OUT})")
    args = parser.parse_args()
    if args.out is not None:
        OUT = args.out
    run(args.stage, CFG)
