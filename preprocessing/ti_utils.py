from __future__ import annotations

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

SEED = 42

GRETA_HOME = os.getcwd()
OUT = os.path.join(GRETA_HOME, "output", "10x_genomics")

BASE_CFG = dict(
    out=OUT,
    celltype_order=("RG, Astro, OPC", "IPC", "V-SVZ", "Deeper Layer", "Upper Layer"),
    progenitor_celltypes=("RG, Astro, OPC", "IPC"),
    # checked against the tools' terminal states and reported; never used to select them
    expected_terminal_celltypes=("Deeper Layer", "Upper Layer"),
    # the one choice the tools cannot make on this data (single timepoint, no
    # velocity): how many fates there are. Which cells are terminal is left to
    # each tool.
    n_lineages=2,
    one_hot_threshold=0.95,
)

# Known markers of the progenitor state each dataset's trajectory starts from,
# used to score cells of the root cell type. Keys are the dataset names
# accepted by ``ti_embed.py --dataset``.
ROOT_MARKERS = {
    # radial glia + cycling progenitors, E18 mouse cortex
    "10x_genomics": ["Sox2", "Pax6", "Hes5", "Fabp7", "Slc1a3", "Mki67", "Top2a", "Ccnd2"],
    # transit-amplifying cells of the hair follicle. Lef1, listed in the
    # preprocessing TAC panel, is left out: on this data it peaks in Hair Shaft,
    # not in the TACs (share_seq_notes.md, marker check).
    "share_seq": ["Shh", "Mki67", "Top2a", "Ccnd1"],
}

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#D55E00",
             "#0072B2", "#CC79A7", "#F0E442", "#000000"]
GREY = "#9A9A9A"
FOCAL = "#0072B2"
ACCENT = "#D55E00"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if sys.platform == "darwin" else rss / 2**20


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


def save_fig(fig, name: str, cfg: dict) -> str:
    path = os.path.join(cfg["out"], name)
    fig.savefig(path)
    plt.close(fig)
    log(f"wrote {path}")
    return path


def read_h5ad(name: str, cfg: dict) -> ad.AnnData:
    path = os.path.join(cfg["out"], name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing")
    return ad.read_h5ad(path)


def write_json(payload: dict, name: str, cfg: dict) -> None:
    path = os.path.join(cfg["out"], name)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    log(f"wrote {path}")


def read_root(cfg: dict) -> dict:
    """Read ``root.json``, written by ``ti_embed.py``."""
    path = os.path.join(cfg["out"], "root.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing --- run ti_embed.py first")
    with open(path) as fh:
        return json.load(fh)


def write_tool_outputs(tool: str, pseudotime: pd.Series, membership: pd.DataFrame,
                       terminals: pd.Series, cfg: dict) -> None:
    """
    Write a tool's pseudotime, membership and terminal cells.

    Parameters
    ----------
    tool
        Tool name, used in the filenames.
    pseudotime
        Pseudotime per cell, indexed by barcode.
    membership
        Cells x lineages membership matrix W, indexed by barcode.
    terminals
        Lineage label per terminal cell, indexed by barcode.
    cfg
        Configuration dictionary.
    """
    if not pseudotime.index.equals(membership.index):
        raise ValueError(f"{tool}: pseudotime and membership index different cells")
    if not np.isfinite(pseudotime.to_numpy(dtype=float)).all():
        raise ValueError(f"{tool}: pseudotime has non-finite values")
    if membership.isna().any().any():
        raise ValueError(f"{tool}: membership has missing values")
    if not membership.columns.is_unique:
        raise ValueError(f"{tool}: lineage labels are not unique: {list(membership.columns)}")
    missing = set(terminals.unique()) ^ set(membership.columns)
    if missing:
        raise ValueError(f"{tool}: terminal labels and membership columns differ: {sorted(missing)}")
    pseudotime.to_csv(os.path.join(cfg["out"], f"pseudotime_{tool}.csv"), header=False)
    membership.to_csv(os.path.join(cfg["out"], f"membership_{tool}.csv"))
    terminals.rename("lineage").to_csv(os.path.join(cfg["out"], f"terminals_{tool}.csv"),
                                       index_label="barcode")
    log(f"wrote pseudotime_{tool}.csv, membership_{tool}.csv, terminals_{tool}.csv")


def read_tool_outputs(tool: str, cfg: dict) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """Read a tool's pseudotime, membership and terminal cells back from ``cfg['out']``."""
    out = cfg["out"]
    p = pd.read_csv(os.path.join(out, f"pseudotime_{tool}.csv"), index_col=0, header=None).iloc[:, 0]
    m = pd.read_csv(os.path.join(out, f"membership_{tool}.csv"), index_col=0, header=0)
    t = pd.read_csv(os.path.join(out, f"terminals_{tool}.csv"), index_col=0).iloc[:, 0]
    p.index, m.index, t.index = p.index.astype(str), m.index.astype(str), t.index.astype(str)
    return p, m, t


def label_states(groups: dict[str, list[str]], celltype: pd.Series) -> dict[str, str]:
    """
    Name each terminal state by the majority annotated cell type of its cells.

    Labels are a description of what a tool found, not a selection criterion.
    When two states share a majority type they are suffixed ``_1``, ``_2``, in
    the order of their original names.

    Parameters
    ----------
    groups
        Original state name -> barcodes of the cells in that state.
    celltype
        Annotated cell type per barcode.

    Returns
    -------
    Original state name -> label.
    """
    majority = {k: celltype.loc[list(v)].astype(str).value_counts().index[0]
                for k, v in sorted(groups.items())}
    counts = pd.Series(majority).value_counts()
    seen: dict[str, int] = {}
    labels = {}
    for k, base in majority.items():
        if counts[base] == 1:
            labels[k] = base
        else:
            seen[base] = seen.get(base, 0) + 1
            labels[k] = f"{base}_{seen[base]}"
    return labels


def check_expected(labels, cfg: dict, tool: str) -> dict:
    """Report expected terminal cell types that a tool did or did not recover."""
    bases = {str(l).rsplit("_", 1)[0] if str(l).rsplit("_", 1)[-1].isdigit() else str(l)
             for l in labels}
    expected = set(cfg["expected_terminal_celltypes"])
    report = dict(recovered=sorted(expected & bases), missing=sorted(expected - bases),
                  unexpected=sorted(bases - expected))
    for c in report["missing"]:
        log(f"  WARNING {tool}: expected terminal type {c!r} not among the terminal states")
    for c in report["unexpected"]:
        log(f"  NOTE {tool}: terminal state of type {c!r} was not expected")
    return report


def lineage_colors(lineages, cfg: dict) -> dict[str, str]:
    """
    Assign a colourblind-safe colour to each lineage.

    Colours are keyed to the base cell type, in the order of
    ``cfg["celltype_order"]``, so a lineage gets the same colour in both
    tools' MuData whatever order the tool returned its columns in.
    """
    lineages = [str(l) for l in lineages]
    if len(lineages) > len(OKABE_ITO):
        raise ValueError(f"{len(lineages)} lineages, only {len(OKABE_ITO)} colours available")
    canonical = [str(c) for c in cfg["celltype_order"]]
    ordered = sorted(lineages, key=lambda l: (canonical.index(l.rsplit("_", 1)[0])
                                              if l.rsplit("_", 1)[0] in canonical
                                              else len(canonical), l))
    return {l: OKABE_ITO[i] for i, l in enumerate(ordered)}


def celltype_colors(cfg: dict) -> dict[str, str]:
    return {c: OKABE_ITO[i] for i, c in enumerate(cfg["celltype_order"])}


def scatter_embedding(ax, adata, color, *, cmap="viridis", title="", key="X_umap",
                      categorical=False, cfg: dict = BASE_CFG, s=4,
                      celltype_key: str = "celltype"):
    xy = adata.obsm[key]
    im = None
    if categorical:
        cols = celltype_colors(cfg)
        for c in cfg["celltype_order"]:
            m = (adata.obs[celltype_key].astype(str) == c).to_numpy()
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], s=s, c=cols[c], linewidths=0,
                           label=f"{c} ({int(m.sum())})", rasterized=True)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3)
    else:
        im = ax.scatter(xy[:, 0], xy[:, 1], s=s, c=color, cmap=cmap, linewidths=0,
                        rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title)
    return im


def mark_cells(ax, adata, barcodes, *, marker="X", s=70, label=None, key="X_umap"):
    """Outline a set of cells on an embedding panel."""
    idx = adata.obs_names.get_indexer(list(barcodes))
    xy = adata.obsm[key][idx[idx >= 0]]
    ax.scatter(xy[:, 0], xy[:, 1], s=s, marker=marker, facecolor="none",
               edgecolor="black", linewidths=0.9, label=label)


def plot_ti(adata, pseudotime: pd.Series, membership: pd.DataFrame, entropy: pd.Series,
            terminals: pd.Series, root: str, tool: str, cfg: dict):
    n = membership.shape[1]
    fig, axes = plt.subplots(1, n + 2, figsize=(3.2 * (n + 2), 3.0))
    letters = "abcdefghij"
    im = scatter_embedding(axes[0], adata, pseudotime.loc[adata.obs_names].to_numpy(),
                           title=f"{tool} pseudotime", cfg=cfg)
    mark_cells(axes[0], adata, [root], marker="*", s=110)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    panel_letter(axes[0], letters[0])
    for i, lin in enumerate(membership.columns):
        ax = axes[i + 1]
        im = scatter_embedding(ax, adata, membership.loc[adata.obs_names, lin].to_numpy(),
                               cmap="magma", title=f"fate probability: {lin}", cfg=cfg)
        mark_cells(ax, adata, terminals.index[terminals == lin])
        fig.colorbar(im, ax=ax, fraction=0.046)
        panel_letter(ax, letters[i + 1])
    im = scatter_embedding(axes[-1], adata, entropy.loc[adata.obs_names].to_numpy(),
                           cmap="cividis", title="fate entropy (high = undecided)", cfg=cfg)
    fig.colorbar(im, ax=axes[-1], fraction=0.046)
    panel_letter(axes[-1], letters[n + 1])
    return fig


def fate_summary(adata, pseudotime: pd.Series, membership: pd.DataFrame, tool: str,
                 cfg: dict) -> pd.DataFrame:
    """
    Summarise W per cell type and test it against GRETA's W contract.

    W must be an ancestry indicator: a progenitor keeps mass in every lineage
    it can still reach. Two failure modes are measured, as in the former
    ``trajectory._contract``: over-commitment (rows effectively one-hot,
    ``max > one_hot_threshold``) and under-commitment (effective number of
    lineages ``exp(H)`` close to the number of lineages even in terminal cell
    types).

    Returns
    -------
    One row per cell type with cell count, median pseudotime, mean row max,
    one-hot fraction, mean effective lineages and mean membership per lineage.
    Also written to ``fate_summary_<tool>.csv``.
    """
    ct = adata.obs["celltype"].astype(str).reindex(membership.index)
    order = [c for c in cfg["celltype_order"] if c in set(ct)]
    p = membership.to_numpy(dtype=float)
    rowmax = p.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -(np.where(p > 0, p * np.log(p), 0.0)).sum(axis=1)
    eff = np.exp(H)
    rows = []
    for c in order:
        m = (ct == c).to_numpy()
        rows.append(dict(
            celltype=c, n_cells=int(m.sum()),
            median_pseudotime=float(np.median(pseudotime.loc[membership.index].to_numpy()[m])),
            mean_rowmax=float(rowmax[m].mean()),
            frac_one_hot=float((rowmax[m] > cfg["one_hot_threshold"]).mean()),
            mean_eff_lineages=float(eff[m].mean()),
            **{f"mean_{lin}": float(p[m, i].mean()) for i, lin in enumerate(membership.columns)}))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(cfg["out"], f"fate_summary_{tool}.csv"), index=False)
    prog = ct.isin(cfg["progenitor_celltypes"]).to_numpy()
    log(f"{tool}: progenitor trunk ({int(prog.sum())} cells) mean effective lineages "
        f"{eff[prog].mean():.3f} of {p.shape[1]}, one-hot fraction "
        f"{float((rowmax[prog] > cfg['one_hot_threshold']).mean()):.1%}")
    log(f"{tool} fate summary:\n" + tab.round(3).to_string(index=False))
    return tab


def plot_fate_summary(adata, pseudotime: pd.Series, membership: pd.DataFrame,
                      tab: pd.DataFrame, tool: str, cfg: dict):
    """Pseudotime per cell type, effective lineages per cell type, mean W per cell type."""
    ct = adata.obs["celltype"].astype(str).reindex(membership.index)
    order = list(tab["celltype"])
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))

    ax = axes[0]
    data = [pseudotime.loc[membership.index].to_numpy()[(ct == c).to_numpy()] for c in order]
    parts = ax.violinplot(data, positions=x, widths=0.85, showextrema=False, showmedians=True)
    for b in parts["bodies"]:
        b.set_facecolor(FOCAL), b.set_alpha(0.55), b.set_edgecolor("none")
    parts["cmedians"].set_color("black")
    ax.set_xticks(x, order, rotation=55, ha="right")
    ax.set_ylabel(f"{tool} pseudotime")
    ax.set_title("pseudotime by cell type")
    panel_letter(ax, "a")

    ax = axes[1]
    p = membership.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = np.exp(-(np.where(p > 0, p * np.log(p), 0.0)).sum(axis=1))
    data = [eff[(ct == c).to_numpy()] for c in order]
    parts = ax.violinplot(data, positions=x, widths=0.85, showextrema=False, showmedians=True)
    for b in parts["bodies"]:
        b.set_facecolor(FOCAL), b.set_alpha(0.55), b.set_edgecolor("none")
    parts["cmedians"].set_color("black")
    ax.axhline(p.shape[1], color=ACCENT, lw=0.9, ls="--")
    ax.axhline(1.0, color="black", lw=0.9, ls=":")
    ax.set_xticks(x, order, rotation=55, ha="right")
    ax.set_ylabel("effective number of lineages exp(H)")
    ax.set_title("dashed = uniform, dotted = one-hot")
    panel_letter(ax, "b")

    ax = axes[2]
    cols = lineage_colors(membership.columns, cfg)
    bottom = np.zeros(len(order))
    for lin in membership.columns:
        v = tab[f"mean_{lin}"].to_numpy()
        ax.bar(x, v, bottom=bottom, color=cols[lin], label=lin, width=0.8)
        bottom += v
    ax.set_xticks(x, order, rotation=55, ha="right")
    ax.set_ylabel("mean fate probability")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("mean W per cell type")
    panel_letter(ax, "c")
    return fig


def assemble(tool: str, provenance: dict, cfg: dict) -> str:
    """
    Build the GRETA input MuData for one trajectory-inference tool.

    Modalities are ``R`` (log-normalised expression from ``rna.h5ad``) and
    ``P`` / ``D`` (promoter / distal activity layers of ``gagam_PDA.h5ad``),
    on the genes shared by both. The GAGAM ``.X`` is not read: it holds
    ``log1p(P) + log1p(D)``, which is not a total activity.

    Adds ``obs['pseudotime']``, ``obs['celltype']``, a sparse categorical
    ``obs['terminal_state']`` (terminal cells labelled, others null),
    ``obsm['membership']``, ``obsm['X_umap']``, ``uns['lineages']``,
    ``uns['terminal_states']`` (colours) and ``uns['greta_ti']`` (provenance).

    Returns
    -------
    Path of the written ``greta_input_<tool>.h5mu``.
    """
    import mudata as md
    from scipy.sparse import csr_matrix, issparse

    rna_full = read_h5ad("rna.h5ad", cfg)
    emb = read_h5ad("rna_embedded.h5ad", cfg)
    gag = read_h5ad("gagam_PDA.h5ad", cfg)
    ptime, W, terminals = read_tool_outputs(tool, cfg)

    genes = pd.Index(sorted(set(rna_full.var_names.astype(str)) & set(gag.var_names.astype(str))))
    log(f"genes: RNA {rna_full.n_vars}, GAGAM {gag.n_vars}, shared {len(genes)}")
    if len(genes) == 0:
        raise ValueError("expression and GAGAM share no gene names")

    cells = rna_full.obs_names.astype(str)
    for name, idx in (("GAGAM", gag.obs_names.astype(str)), ("embedding", emb.obs_names.astype(str)),
                      ("pseudotime", ptime.index), ("membership", W.index)):
        missing = ~cells.isin(idx)
        if missing.any():
            log(f"  {tool}/{name}: dropping {int(missing.sum())} cells absent there")
        cells = cells[~missing]

    r = rna_full[cells, genes]
    g = gag[cells, genes]
    mods = {"R": ad.AnnData(X=(r.X.tocsr() if issparse(r.X) else csr_matrix(r.X)),
                            obs=r.obs.copy(), var=r.var.copy())}
    for key in ("P", "D"):
        mods[key] = ad.AnnData(X=csr_matrix(g.layers[key]), obs=g.obs.copy(), var=g.var.copy())

    mdata = md.MuData(mods)
    names = mdata.obs_names
    wm = W.loc[names].astype(np.float64)
    lineages = list(wm.columns.astype(str))
    mdata.obs["pseudotime"] = ptime.loc[names].to_numpy(dtype=np.float64)
    mdata.obs["celltype"] = r.obs["celltype"].loc[names].to_numpy()
    ts = terminals.reindex(names)
    mdata.obs["terminal_state"] = pd.Categorical(ts.to_numpy(), categories=lineages)
    unobserved = [l for l in lineages if not (ts == l).any()]
    if unobserved:
        raise ValueError(f"{tool}: lineages with no terminal cell among assembled cells: {unobserved}")
    mdata.obsm["membership"] = wm
    mdata.obsm["X_umap"] = np.asarray(emb[names].obsm["X_umap"], dtype=np.float64)
    mdata.uns["lineages"] = lineages
    mdata.uns["terminal_states"] = lineage_colors(lineages, cfg)
    mdata.uns["greta_gagam"] = dict(gag.uns.get("greta_gagam", {}))
    mdata.uns["greta_transform"] = str(gag.uns.get("greta_transform",
                                                   "P, D = log1p(raw / size_factor)"))
    mdata.uns["greta_ti"] = {"tool": tool, **provenance}

    path = os.path.join(cfg["out"], f"greta_input_{tool}.h5mu")
    mdata.write(path)
    log(f"wrote {path}")
    for k, v in mdata.mod.items():
        log(f"  mod[{k}] {v.shape}")
    log(f"  lineages {lineages}; terminal cells per lineage "
        f"{mdata.obs['terminal_state'].value_counts().to_dict()}")
    return path
