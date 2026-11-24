"""
Figures of evaluation.py (design D13 of within-lineage-clustering). Every function returns a matplotlib Figure; `save` writes it as PNG and PDF.

    cluster_palette        one colour per cluster, shared by all figures of a set
    plot_k_selection       silhouette against the swept parameter, chosen value marked
    plot_distance_heatmap  distance matrix ordered by the dendrogram (or by cluster), cluster bar
    plot_clusters_3d       one 3D panel per cluster: members thin, medoid bold and named
    plot_medoid_views      per cluster: medoid in 3D and in the D-E, P-D, P-E planes
    plot_timing            u_half per cluster and modality; event orders per cluster
    plot_evaluation        stability: subsample ARI; mean Jaccard per cluster
    plot_gene_embedding    2D metric MDS of the precomputed distance

Callers choose the backend (evaluation.py uses Agg).
"""
from __future__ import annotations

import inspect
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.lines import Line2D

AXIS_NAMES = ("E", "P", "D")
MAX_HEATMAP_GENES = 1500        # larger matrices are subsampled evenly along the display order
MAX_MEMBERS_3D = 40             # member curves drawn per cluster panel
DPI = 200


# ======================================================================= shared
def cluster_palette(clusters) -> dict:
    """{cluster: hex colour}: tab10 up to 10 clusters, tab20 up to 20, then evenly spaced hues."""
    clusters = list(clusters)
    n = len(clusters)
    if n <= 10:
        cols = plt.get_cmap("tab10").colors[:n]
    elif n <= 20:
        cols = plt.get_cmap("tab20").colors[:n]
    else:
        cols = plt.get_cmap("hsv")(np.linspace(0, 1, n, endpoint=False))
    return {c: to_hex(col) for c, col in zip(clusters, cols)}


def save(fig, path: str) -> None:
    """Write `path`.png and `path`.pdf (a trailing extension is dropped) and close the figure."""
    base, ext = os.path.splitext(path)
    if ext.lower() not in (".png", ".pdf"):
        base = path
    folder = os.path.dirname(base)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    plt.close(fig)


def _grid(n: int, ncols: int = 4) -> tuple[int, int]:
    ncols = max(1, min(ncols, n))
    return int(np.ceil(n / ncols)), ncols


def _clusters(labels) -> list:
    return sorted(np.unique(np.asarray(labels)).tolist())


# ================================================================== k selection
def plot_k_selection(scores: pd.DataFrame, param, param_name: str, title: str = ""):
    """Silhouette against the parameter; open markers fail min_cluster_size; chosen value marked."""
    s = scores.sort_values(param_name)
    x = s[param_name].to_numpy(dtype=float)
    y = s["silhouette"].to_numpy(dtype=float)
    ok = s["eligible"].to_numpy(dtype=bool) if "eligible" in s else np.ones(len(s), bool)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(x, y, color="0.6", lw=1, zorder=1)
    ax.scatter(x[ok], y[ok], color="0.2", s=28, zorder=2, label="smallest cluster >= min size")
    ax.scatter(x[~ok], y[~ok], facecolor="white", edgecolor="0.2", s=28, zorder=2,
               label="smallest cluster < min size")
    ax.axvline(float(param), color="tab:red", ls="--", lw=1)
    sel = np.isclose(x, float(param))
    if sel.any():
        ax.scatter(x[sel], y[sel], color="tab:red", s=60, zorder=3,
                   label=f"chosen {param_name} = {float(param):g}")
    if param_name != "k" and "n_clusters" in s:          # leiden: show the k each value gives
        for xi, yi, k in zip(x, y, s["n_clusters"].to_numpy()):
            if np.isfinite(yi):
                ax.annotate(str(int(k)), (xi, yi), textcoords="offset points", xytext=(0, 5),
                            ha="center", fontsize=7, color="0.3")
        ax.set_xscale("log")
    ax.set_xlabel(param_name)
    ax.set_ylabel("silhouette")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


# =============================================================== distance heatmap
def plot_distance_heatmap(D, labels, pal: dict, Z=None, title: str = ""):
    """D ordered by the dendrogram leaves when Z is given, otherwise by cluster; cluster colour bar."""
    from scipy.cluster.hierarchy import leaves_list
    D = np.asarray(D, dtype=np.float32)
    labels = np.asarray(labels)
    G = D.shape[0]
    if Z is not None and np.asarray(Z).shape[0] == G - 1:
        order = leaves_list(np.asarray(Z, dtype=np.float64))
    else:
        order = np.lexsort((D.mean(1), labels))          # by cluster, then by mean distance
    note = ""
    if G > MAX_HEATMAP_GENES:
        order = order[np.linspace(0, G - 1, MAX_HEATMAP_GENES).round().astype(int)]
        note = f" ({MAX_HEATMAP_GENES} of {G} genes, evenly along the order)"
    Do = D[np.ix_(order, order)]
    lo = labels[order]
    clusters = _clusters(labels)
    code = {c: i for i, c in enumerate(clusters)}
    bar = np.array([code[c] for c in lo])[None, :]
    cmap_bar = ListedColormap([pal[c] for c in clusters])

    fig = plt.figure(figsize=(6.4, 6.0))
    ax_bar = fig.add_axes([0.10, 0.86, 0.72, 0.03])
    ax = fig.add_axes([0.10, 0.08, 0.72, 0.77])
    ax_cb = fig.add_axes([0.85, 0.08, 0.03, 0.77])
    ax_bar.imshow(bar, aspect="auto", cmap=cmap_bar, vmin=-0.5, vmax=len(clusters) - 0.5,
                  interpolation="nearest")
    ax_bar.set_axis_off()
    vmax = float(np.nanpercentile(Do, 99)) if Do.size else 1.0
    im = ax.imshow(Do, aspect="auto", cmap="viridis_r", vmin=0, vmax=vmax or None,
                   interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("genes")
    ax.set_ylabel("genes")
    fig.colorbar(im, cax=ax_cb, label="distance")
    handles = [Line2D([], [], marker="s", ls="", color=pal[c], label=f"{c} (n={int((labels == c).sum())})")
               for c in clusters]
    ax_bar.legend(handles=handles, ncol=min(len(clusters), 6), fontsize=6, frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title + note, fontsize=9, y=0.995)
    return fig


# =================================================================== clusters 3D
def plot_clusters_3d(X, genes, labels, medoids: dict, u, pal: dict, title: str = "", seed: int = 0):
    """X (G, P, 3) normalized portraits. One panel per cluster; members thin, medoid bold."""
    X = np.asarray(X, dtype=np.float64)
    genes = pd.Index(genes).astype(str)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    clusters = _clusters(labels)
    nrows, ncols = _grid(len(clusters), 4)
    fig = plt.figure(figsize=(3.6 * ncols, 3.4 * nrows))
    finite = X[np.isfinite(X).all(axis=(1, 2))]
    lims = [(finite[:, :, j].min(), finite[:, :, j].max()) if len(finite) else (-1, 1)
            for j in range(3)]
    for i, c in enumerate(clusters):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        idx = np.flatnonzero(labels == c)
        shown = idx if idx.size <= MAX_MEMBERS_3D else np.sort(rng.choice(idx, MAX_MEMBERS_3D,
                                                                          replace=False))
        for g in shown:
            ax.plot(X[g, :, 0], X[g, :, 1], X[g, :, 2], color=pal[c], lw=0.5, alpha=0.35)
        med = medoids.get(int(c)) if medoids else None
        if med is not None and med in genes:
            m = genes.get_loc(med)
            ax.plot(X[m, :, 0], X[m, :, 1], X[m, :, 2], color="black", lw=2.2)
            ax.scatter(*X[m, 0], color="black", marker="o", s=18)             # start
            ax.scatter(*X[m, -1], color="black", marker=">", s=24)            # end
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
        ax.set_xlabel(AXIS_NAMES[0], fontsize=8, labelpad=-8)
        ax.set_ylabel(AXIS_NAMES[1], fontsize=8, labelpad=-8)
        ax.set_zlabel(AXIS_NAMES[2], fontsize=8, labelpad=-8)
        ax.tick_params(labelsize=0, length=0)
        ax.set_title(f"cluster {c} (n={idx.size})" + (f"\nmedoid {med}" if med else ""),
                     fontsize=8, color=pal[c])
    fig.suptitle(title + f"  (up to {MAX_MEMBERS_3D} members per panel; o start, > end)",
                 fontsize=9)
    fig.tight_layout()
    return fig


# ================================================================ medoid views
VIEWS_2D = (("E", "D"), ("D", "P"), ("E", "P"))      # (x, y): D vs E, P vs D, P vs E
MAX_MEMBERS_VIEWS = 30


def plot_medoid_views(X, genes, labels, medoids: dict, pal: dict, modalities=AXIS_NAMES,
                      title: str = "", seed: int = 0):
    """One row per cluster: the medoid's portrait in 3D (E, P, D) and in the three planes D vs E,
    P vs D and P vs E; members thin in the cluster colour, medoid bold, o start, > end.
    X (G, P, M) normalized portraits; with two modalities only the P vs E plane is drawn."""
    X = np.asarray(X, dtype=np.float64)
    genes = pd.Index(genes).astype(str)
    labels = np.asarray(labels)
    mods = list(modalities)
    rng = np.random.default_rng(seed)
    clusters = _clusters(labels)
    views = [v for v in VIEWS_2D if v[0] in mods and v[1] in mods]
    three_d = len(mods) == 3
    ncols = len(views) + int(three_d)
    fig = plt.figure(figsize=(2.9 * ncols, 2.7 * len(clusters) + 0.5))
    finite = X[np.isfinite(X).all(axis=(1, 2))]
    pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    lims = {m: pad(finite[:, :, j].min(), finite[:, :, j].max()) if len(finite) else (-1, 1)
            for j, m in enumerate(mods)}

    for r, c in enumerate(clusters):
        idx = np.flatnonzero(labels == c)
        shown = idx if idx.size <= MAX_MEMBERS_VIEWS else np.sort(rng.choice(idx, MAX_MEMBERS_VIEWS,
                                                                            replace=False))
        med = medoids.get(int(c)) if medoids else None
        m = genes.get_loc(med) if med is not None and med in genes else None
        col = 0
        if three_d:
            ax = fig.add_subplot(len(clusters), ncols, r * ncols + 1, projection="3d")
            j = [mods.index(a) for a in ("E", "P", "D")]
            for g in shown:
                ax.plot(*(X[g, :, k] for k in j), color=pal[c], lw=0.5, alpha=0.3)
            if m is not None:
                ax.plot(*(X[m, :, k] for k in j), color="black", lw=2.0)
                ax.scatter(*(X[m, 0, k] for k in j), color="black", marker="o", s=16)
                ax.scatter(*(X[m, -1, k] for k in j), color="black", marker=">", s=22)
            ax.set_xlim(*lims["E"]); ax.set_ylim(*lims["P"]); ax.set_zlim(*lims["D"])
            for setter, name in ((ax.set_xlabel, "E"), (ax.set_ylabel, "P"), (ax.set_zlabel, "D")):
                setter(name, fontsize=7, labelpad=-10)
            ax.tick_params(labelsize=0, length=0)
            ax.set_title(f"cluster {c} (n={idx.size})" + (f"\nmedoid {med}" if med else ""),
                         fontsize=8, color=pal[c])
            col = 1
        for v, (xa, ya) in enumerate(views):
            ax = fig.add_subplot(len(clusters), ncols, r * ncols + col + v + 1)
            jx, jy = mods.index(xa), mods.index(ya)
            for g in shown:
                ax.plot(X[g, :, jx], X[g, :, jy], color=pal[c], lw=0.5, alpha=0.3)
            if m is not None:
                ax.plot(X[m, :, jx], X[m, :, jy], color="black", lw=1.8)
                ax.scatter(X[m, 0, jx], X[m, 0, jy], color="black", marker="o", s=16, zorder=3)
                ax.scatter(X[m, -1, jx], X[m, -1, jy], color="black", marker=">", s=22, zorder=3)
            ax.axhline(0, color="0.85", lw=0.5, zorder=0)
            ax.axvline(0, color="0.85", lw=0.5, zorder=0)
            ax.set_xlim(*lims[xa]); ax.set_ylim(*lims[ya])
            ax.set_xlabel(xa, fontsize=7, labelpad=1)
            ax.set_ylabel(ya, fontsize=7, labelpad=1)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(f"{ya} vs {xa}", fontsize=8)
            if not three_d and v == 0:
                ax.set_title(f"cluster {c} (n={idx.size})" + (f", medoid {med}" if med else ""),
                             fontsize=8, color=pal[c])
    fig.suptitle(title + f"  (medoid bold, up to {MAX_MEMBERS_VIEWS} members thin; o start, > end)",
                 fontsize=9)
    fig.tight_layout()
    return fig


# ======================================================================== timing
def plot_timing(timing: pd.DataFrame, labels, pal: dict, modalities=AXIS_NAMES, title: str = "",
                seed: int = 0, top_orders: int = 6):
    """Top: u_half of each modality per cluster (strip + median). Bottom: event orders per cluster."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    clusters = _clusters(labels)
    mods = list(modalities)
    fig, axes = plt.subplots(2, len(mods), figsize=(3.3 * len(mods), 6.2), squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.2, 1]))
    for j, m in enumerate(mods):
        ax = axes[0, j]
        col = f"u_half_{m}"
        vals = timing[col].to_numpy(dtype=float) if col in timing else np.full(len(labels), np.nan)
        for x, c in enumerate(clusters):
            v = vals[labels == c]
            v = v[np.isfinite(v)]
            if v.size:
                ax.scatter(x + rng.uniform(-0.25, 0.25, v.size), v, s=4, color=pal[c], alpha=0.5,
                           lw=0)
                ax.hlines(np.median(v), x - 0.35, x + 0.35, color="black", lw=1.5)
        ax.set_xticks(range(len(clusters)))
        ax.set_xticklabels([str(c) for c in clusters], fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(f"{m}: u at half change", fontsize=8)
        ax.set_xlabel("cluster", fontsize=8)
        if j == 0:
            ax.set_ylabel("u_half", fontsize=8)

    gs = axes[1, 0].get_gridspec()
    for ax in axes[1]:
        ax.remove()
    ax = fig.add_subplot(gs[1, :])
    orders = timing["order"].fillna("").astype(str).replace("", "none").to_numpy() \
        if "order" in timing else np.full(len(labels), "none")
    top = pd.Series(orders).value_counts().index[:top_orders].tolist()
    cats = top + (["other"] if len(set(orders) - set(top)) else [])
    frac = np.zeros((len(clusters), len(cats)))
    for i, c in enumerate(clusters):
        o = orders[labels == c]
        for k, cat in enumerate(cats):
            frac[i, k] = np.mean(~np.isin(o, top)) if cat == "other" else np.mean(o == cat)
    cmap = plt.get_cmap("Set2")
    left = np.zeros(len(clusters))
    for k, cat in enumerate(cats):
        ax.barh(range(len(clusters)), frac[:, k], left=left, color="0.85" if cat == "other"
                else cmap(k % 8), edgecolor="white", label=cat.replace("<", " < "))
        left += frac[:, k]
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels([str(c) for c in clusters], fontsize=7)
    for t, c in zip(ax.get_yticklabels(), clusters):
        t.set_color(pal[c])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of genes", fontsize=8)
    ax.set_ylabel("cluster", fontsize=8)
    ax.set_title("order of half-change events", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


# ==================================================================== evaluation
def plot_evaluation(stability_ari: float, stab_cl: pd.DataFrame, pal: dict, title: str = ""):
    """Left: mean ARI over the gene subsamples. Right: mean Jaccard per cluster over them."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4),
                                 gridspec_kw=dict(width_ratios=[1, 1.3]))
    v = float(stability_ari)
    known = np.isfinite(v)
    a1.barh([0], [v if known else 0.0], color="0.45")
    a1.text(max(v, 0) + 0.02 if known else 0.02, 0, f"{v:.2f}" if known else "n/a",
            va="center", fontsize=7)
    a1.set_yticks([0])
    a1.set_yticklabels(["stability (subsample ARI)"], fontsize=7)
    a1.set_xlim(min(0.0, v if known else 0.0) - 0.05, 1.1)
    a1.axvline(0, color="0.3", lw=0.6)
    a1.set_xlabel("adjusted Rand index", fontsize=8)

    st = stab_cl.sort_values("cluster")
    cl = st["cluster"].to_numpy()
    jac = st["mean_jaccard"].to_numpy(dtype=float)
    a2.bar(range(len(cl)), np.nan_to_num(jac), color=[pal.get(c, "0.5") for c in cl])
    for x, (v, n) in enumerate(zip(jac, st["size"].to_numpy())):
        a2.text(x, (v if np.isfinite(v) else 0) + 0.02, f"n={int(n)}", ha="center", fontsize=6)
    for h, ls in ((0.5, ":"), (0.75, "--")):           # Hennig (2007): dissolved / stable
        a2.axhline(h, color="0.4", lw=0.7, ls=ls)
    a2.set_xticks(range(len(cl)))
    a2.set_xticklabels([str(c) for c in cl], fontsize=7)
    a2.set_ylim(0, 1.1)
    a2.set_xlabel("cluster", fontsize=8)
    a2.set_ylabel("mean Jaccard (subsamples)", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


# ================================================================ gene embedding
def _mds(seed: int):
    """sklearn MDS on precomputed dissimilarities, whichever parameter names the version uses."""
    from sklearn.manifold import MDS
    params = inspect.signature(MDS).parameters
    kw = dict(n_components=2, random_state=seed)
    if "metric_mds" in params:                       # >= 1.8: metric names the input distance
        kw.update(metric="precomputed", metric_mds=True)
    else:
        kw.update(dissimilarity="precomputed", metric=True)
    if "n_init" in params:
        kw["n_init"] = 1
    return MDS(**kw)


def plot_gene_embedding(D, labels, pal: dict, medoids: dict, genes, seed: int = 0, title: str = ""):
    """2D metric MDS of D, coloured by cluster, medoids named. An approximation for non-metric D."""
    D = np.asarray(D, dtype=np.float64)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    labels = np.asarray(labels)
    genes = pd.Index(genes).astype(str)
    Y = _mds(seed).fit_transform(D)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for c in _clusters(labels):
        sel = labels == c
        ax.scatter(Y[sel, 0], Y[sel, 1], s=6, color=pal[c], alpha=0.7, lw=0,
                   label=f"{c} (n={int(sel.sum())})")
    for c, g in (medoids or {}).items():
        if g in genes:
            i = genes.get_loc(g)
            ax.scatter(*Y[i], s=40, color=pal.get(c, "black"), edgecolor="black", zorder=3)
            ax.annotate(g, Y[i], textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6, frameon=False, markerscale=2, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    return fig
