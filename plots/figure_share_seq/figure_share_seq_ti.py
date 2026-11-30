"""
First figure of the paper (one dataset, one TI tool), on a landscape A4 text-block page:

    a  UMAP coloured by the fate probabilities, as CellRank draws them on one plot (each cell takes the colour
       of its most likely terminal state, faded towards grey as that probability decreases); the DPT root cell
       used for the pseudotime is marked with a cross; terminal states in one legend line below the plot
    b  pseudotime of the cells of each annotated cell type (grey violins, rows ordered by median pseudotime)
    c  marker genes of the preprocessing (CFG["marker_genes"]): mean expression per cell type, min-max scaled
       per gene over the cell types, grouped by marker group; rows aligned with b
    d  Hair Shaft lineage: median portrait of each k-medoids cluster (per-axis median of the normalised curves
       over the genes in which the axis is used) in the E-D, D-P and E-P planes (open circle:
       start, arrow: end); title: cluster, dominant axis and direction, mean subsampling Jaccard
    e  timing descriptors per Hair Shaft cluster (half-change point, width, return): median and interquartile
       range per axis over the genes in which the axis is tested; on top, share of genes with E tested
    f  fitted curves of Trps1 and Lef1 along the Hair Shaft lineage, each axis min-max scaled, dotted lines at
       the half-change points; title: paired lag of D
    g  cluster lags of D and P with respect to E (weighted median, 95% bootstrap CI), expression-dominant
       clusters of the Hair Shaft and IRS lineages

Reads <root>/greta_input_<tool>.h5mu, root.json, rna.h5ad and the main portrait and evaluation runs.
Saves <out>/figure_<dataset>_ti_<tool>.svg / .pdf / .png.

    python plots/figure_share_seq/figure_share_seq_ti.py --root <output>/share_seq --dataset share_seq --tool cellrank \
        --out <output>/share_seq/lineage_figures
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mudata as md  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # greta/

FS = 8                                    # base font size
LAB = FS - 1                              # every label, tick label and title (as the colour-bar label)
plt.rcParams.update({"font.size": FS, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
PAGE = (8.74, 5.9)                        # SCITEPRESS text block turned landscape, leaving room for the caption
GREY = np.array(to_rgb("#d9d9d9"))
VIOLIN = "#a6a6a6"                        # one colour for every cell type in b
# display names of cell types and lineages; any other keeps its own name
CELLTYPE = {"share_seq": {"Hair Shaft-cuticle.cortex": "Hair Shaft"}}
LINEAGE = {"share_seq": {"Hair Shaft-cuticle.cortex": "Hair Shaft", "TAC-2": "TAC-2 (IRS)"}}
GROUP = {"TAC / proliferation": "TAC / prolif.", "hair shaft cortex": "hair shaft"}
TOOL = {"cellrank": "CellRank", "palantir": "Palantir"}


def letter(fig, ax, s, dx=0.35):
    """Panel letter dx inches left of the axes (past the tick labels) and just above its top."""
    x0, _, _, y1 = ax.get_position().extents
    fig.text(x0 - dx / fig.get_figwidth(), y1 + 0.012, s, fontsize=FS + 3, fontweight="bold", ha="left", va="bottom")


def fate_colours(W, colours):
    """One RGB per cell: colour of the most likely state, mixed with grey by its probability, each lineage's
    probabilities scaled to its own maximum (CellRank, plot_fate_probabilities with same_plot=True)."""
    P = W.to_numpy(dtype=float)
    P = P / np.nanmax(P, axis=0, keepdims=True)
    best = np.nanargmax(P, axis=1)
    w = P[np.arange(len(P)), best][:, None]
    base = np.array([to_rgb(colours[c]) for c in W.columns])[best]
    return w * base + (1 - w) * GREY, w.ravel()


def panel_fates(ax, mdata, root, colours, lin_names):
    xy = np.asarray(mdata.obsm["X_umap"])
    W = mdata.obsm["membership"]
    W = W if isinstance(W, pd.DataFrame) else pd.DataFrame(W, index=mdata.obs_names, columns=mdata.uns["lineages"])
    rgb, w = fate_colours(W, colours)
    o = np.argsort(w)                                                  # strongest assignments drawn on top
    ax.scatter(xy[o, 0], xy[o, 1], c=rgb[o], s=1.5, lw=0, rasterized=True)
    i = mdata.obs_names.get_loc(root)
    ax.scatter(*xy[i], marker="X", s=45, c="black", edgecolors="white", linewidths=0.8, zorder=5)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("UMAP 1", fontsize=LAB), ax.set_ylabel("UMAP 2", fontsize=LAB)
    ax.set_title("fate probabilities", fontsize=LAB)
    h = [plt.Line2D([], [], ls="", marker="o", ms=6, color=colours[c]) for c in W.columns] + \
        [plt.Line2D([], [], ls="", marker="X", ms=7, color="black", mec="white")]
    lab = [lin_names.get(c, c) for c in W.columns] + ["DPT root cell"]
    fig = ax.figure
    x0, y0 = ax.get_position().x0, ax.get_position().y0
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.03, y0 - 0.3 / fig.get_figheight()), ncol=len(lab),
              frameon=False,
              fontsize=FS - 1.5, handletextpad=0.05, columnspacing=0.3, borderaxespad=0)


def panel_violins(ax, mdata, order, ct_names, colours):
    pt, ct = mdata.obs["pseudotime"].astype(float), mdata.obs["celltype"].astype(str)
    data = [pt[ct == c].dropna().to_numpy() for c in order]
    pos = np.arange(len(order))[::-1]
    parts = ax.violinplot(data, positions=pos, orientation="horizontal", widths=0.8, showextrema=False)
    for body, c in zip(parts["bodies"], order):
        body.set_facecolor(VIOLIN), body.set_edgecolor("0.25")
        body.set_linewidth(0.5), body.set_alpha(0.85)
    for y, d in zip(pos, data):
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        ax.plot([q1, q3], [y, y], color="0.15", lw=2, solid_capstyle="butt")
        ax.plot(med, y, "o", ms=3.5, color="white", mec="0.15", mew=0.6)
    ax.set_yticks(pos, [ct_names.get(c, c) for c in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, 1)
    ax.set_xlabel("pseudotime", fontsize=LAB)
    ax.tick_params(labelsize=LAB)
    ax.grid(axis="x", color="0.92", lw=0.5), ax.set_axisbelow(True)


def marker_means(root, dataset, order):
    """Cell types x marker genes: mean expression (rna.h5ad .X) scaled to [0, 1] per gene over the cell types,
    as in the marker check of the preprocessing; genes absent from the matrix are dropped."""
    import anndata as ad
    groups = importlib.import_module(f"preprocessing.{dataset}").CFG["marker_genes"]
    rna = ad.read_h5ad(os.path.join(root, "rna.h5ad"))
    ct = rna.obs["celltype"].astype(str).to_numpy()
    panel = {g: [x for x in v if x in rna.var_names] for g, v in groups.items()}
    panel = {g: v for g, v in panel.items() if v}
    genes = [x for v in panel.values() for x in v]
    X = rna[:, genes].X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    means = pd.DataFrame([X[ct == c].mean(axis=0) for c in order], index=order, columns=genes)
    rng = (means.max() - means.min()).replace(0.0, np.nan)
    return (means - means.min()) / rng, panel


def panel_markers(fig, ax, scaled, panel, ct_names):
    im = ax.imshow(scaled.to_numpy(dtype=float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(scaled.shape[1]), scaled.columns, rotation=45, ha="right", rotation_mode="anchor",
                  fontstyle="italic")
    ax.set_yticks(range(scaled.shape[0]), [ct_names.get(c, c) for c in scaled.index], rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.tick_params(length=0, labelsize=LAB)
    ax.tick_params(axis="y", pad=9)
    for s in ax.spines.values():
        s.set_visible(False)
    j = 0
    for g, v in panel.items():                                         # marker groups: bracket and name on top
        lo, hi = j - 0.5, j + len(v) - 0.5
        if j:
            ax.axvline(lo, color="white", lw=1.5)
        ax.annotate("", xy=(lo + 0.1, -0.75), xytext=(hi - 0.1, -0.75), xycoords="data",
                    arrowprops=dict(arrowstyle="-", color="0.2", lw=0.8), annotation_clip=False)
        ax.text((lo + hi) / 2, -0.95, GROUP.get(g, g), ha="center", va="bottom", fontsize=LAB)
        j += len(v)
    x0, y0, x1, _ = ax.get_position().extents
    cax = fig.add_axes([x1 + 0.012, y0, 0.01, ax.get_position().height])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.set_label("scaled mean expression", fontsize=LAB)
    cb.ax.tick_params(labelsize=LAB, length=2), cb.outline.set_linewidth(0.4)



# ======================================================================= rows 2-3: clusters and timing
AXC = {"E": "#b23a3a", "P": "#b07a12", "D": "#2b5fa6"}              # axis colours (as the cluster figures)
AXES = ("E", "P", "D")
MAIN = ("alpha0.1_K20_beta10_qlo0.01_qhi0.99/regcurve/perm10000*/alpha0.05_det0.05_pvgene_confirmnone/"
        "genesscreened_flattenfalse_axissigma_centremean_scalerms_grid50_splittrue")
RUNS = dict(portraits="portraits/" + MAIN,
            evaluation="evaluation/" + MAIN + "/l2/kmedoids*/*ampw*")
HS, IRS = "Hair_Shaft_cuticle.cortex", "TAC_2"
KNOWN = ("Trps1", "Lef1")                                            # hair-shaft regulators (Ma et al. 2020)
CELL_CYCLE = ("Mki67", "Top2a", "Ccnb1", "Cdk1", "Ccna2", "Birc5", "Aurkb", "Cenpf", "Pcna", "Mcm2")
ARROW = {"up": "↑", "down": "↓"}


def run_dir(root, name):
    import glob
    found = glob.glob(os.path.join(root, RUNS[name]))
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: expected one run folder under {root}, found {found}")
    return found[0]


def load_set(root, dataset, tool, lin):
    """Portrait cube (G, P, 3) normalised and fitted, grid u, per-gene and per-cluster evaluation tables."""
    import anndata as ad
    sid = f"{dataset}-{tool}-{lin}__3d"
    a = ad.read_h5ad(os.path.join(run_dir(root, "portraits"), f"{sid}.h5ad"))
    u = np.asarray(a.uns["u_grid"], float)
    cube = lambda M: np.asarray(M, float).reshape(a.n_obs, 3, len(u)).transpose(0, 2, 1)
    ev = run_dir(root, "evaluation")
    g = pd.read_csv(os.path.join(ev, f"{sid}_genes.tsv"), sep="\t", index_col="gene")
    cl = pd.read_csv(os.path.join(ev, f"{sid}_clusters.tsv"), sep="\t").set_index("cluster")
    genes = pd.Index(a.obs_names).astype(str)
    g = g.reindex(genes)
    for m in AXES:                                                     # used_<m> as real booleans
        g[f"used_{m}"] = g[f"used_{m}"].astype(str).str.lower().eq("true")
    return dict(sid=sid, u=u, X=cube(a.X), F=cube(a.layers["fitted"]), genes=genes, g=g, cl=cl)


def cluster_label(row):
    """'E↑', 'D↓', ... from the dominant axis and direction of a cluster."""
    return f"{row['dominant_axis']}{ARROW.get(str(row['dominant_direction']), '')}"


def cluster_order(cl):
    """E-, D-, then P-dominant clusters, rising before falling."""
    rank = {"E": 0, "D": 1, "P": 2}
    return sorted(cl.index, key=lambda c: (rank.get(cl.at[c, "dominant_axis"], 3),
                                           str(cl.at[c, "dominant_direction"]) != "up", c))


def panel_portraits(fig, slots, d):
    """d: per cluster, median normalised curve of each axis (genes in which the axis is used) and its IQR."""
    u, X, g, cl = d["u"], d["X"], d["g"], d["cl"]
    labels = g["cluster"].to_numpy()
    lim = 0.0
    out = []
    for ax, c in zip(slots, cluster_order(cl)):
        for j, m in enumerate(AXES):
            used = (labels == c) & g[f"used_{m}"].astype(bool).to_numpy()
            if used.sum() < 5:
                continue
            q1, med, q3 = np.percentile(X[used, :, j], [25, 50, 75], axis=0)
            ax.fill_between(u, q1, q3, color=AXC[m], alpha=0.18, lw=0)
            ax.plot(u, med, color=AXC[m], lw=1.3)
            lim = max(lim, np.abs(q1).max(), np.abs(q3).max())
        ax.axhline(0, color="0.8", lw=0.5, zorder=0)
        ax.set_title(f"c{c} {cluster_label(cl.loc[c])}  n={int(cl.at[c, 'size']):,}", fontsize=LAB, pad=2)
        ax.text(0.03, 0.03, f"J = {cl.at[c, 'mean_jaccard']:.2f}", transform=ax.transAxes, fontsize=LAB - 1,
                color="0.35", va="bottom")
        ax.set_xticks([0, 0.5, 1], ["0", "", "1"]), ax.tick_params(labelsize=LAB - 1, length=2)
        out.append(ax)
    for i, ax in enumerate(out):
        ax.set_ylim(-1.05 * lim, 1.05 * lim)
        if i:
            ax.set_yticklabels([])
    out[0].set_ylabel("portrait (scaled)", fontsize=LAB)
    for ax in out:
        ax.set_xlabel("$u$", fontsize=LAB, labelpad=0)
    return [c for c in cluster_order(cl)]


PLANES = (("E", "D"), ("D", "P"), ("E", "P"))                      # 2D views of the portraits


def median_portrait(d, c, min_genes=5):
    """(P, 3) median normalised curve of each axis over the genes of cluster c in which the axis is used;
    an axis used in fewer than min_genes genes is left at zero."""
    labels = d["g"]["cluster"].to_numpy()
    out = np.zeros((len(d["u"]), 3))
    for j, m in enumerate(AXES):
        used = (labels == c) & d["g"][f"used_{m}"].to_numpy()
        if used.sum() >= min_genes:
            out[:, j] = np.median(d["X"][used, :, j], axis=0)
    return out


def panel_medoids(fig, grid, d):
    """d: median portrait of each cluster (per-axis median over the genes with the axis used) in the E-D, D-P
    and E-P planes; open circle = start, arrow = end. grid[i][j]: plane i, cluster j (cluster_order)."""
    from sklearn.metrics import silhouette_samples
    cl = d["cl"]
    order = cluster_order(cl)
    curves = {c: median_portrait(d, c) for c in order}
    labels = d["g"]["cluster"].to_numpy()
    sil = silhouette_samples(d["X"].reshape(len(labels), -1), labels)   # L2 on the clustered portraits
    sil_c = {c: float(np.mean(sil[labels == c])) for c in order}
    print("overall silhouette", round(float(sil.mean()), 3), {c: round(v, 3) for c, v in sil_c.items()})
    lim = 1.08 * max(np.abs(v).max() for v in curves.values())
    for j, c in enumerate(order):
        M = curves[c]
        for i, (mx, my) in enumerate(PLANES):
            ax = grid[i][j]
            x, y = M[:, AXES.index(mx)], M[:, AXES.index(my)]
            ax.plot(x, y, color="0.15", lw=1.3)
            ax.plot(x[0], y[0], "o", ms=3, mfc="white", mec="0.15", mew=0.8, zorder=3)
            ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-3], y[-3]),
                        arrowprops=dict(arrowstyle="-|>", color="0.15", lw=1, mutation_scale=7))
            ax.axhline(0, color="0.88", lw=0.5, zorder=0), ax.axvline(0, color="0.88", lw=0.5, zorder=0)
            ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_aspect("equal")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(mx, fontsize=LAB - 1, labelpad=1, color=AXC[mx])
            ax.set_ylabel(my, fontsize=LAB - 1, labelpad=1, color=AXC[my])
            if i == 0:
                ax.set_title(f"c{c}: {cluster_label(cl.loc[c])}, s = {sil_c[c]:.2f}\nJ = {cl.at[c, 'mean_jaccard']:.2f}",
                             fontsize=LAB - 1, pad=3, linespacing=1.1)
    return order


def panel_known(slots, d):
    """f: fitted curves of known regulators, each axis rescaled to [0, 1], with half-change points."""
    u, F, g = d["u"], d["F"], d["g"]
    idx = {x: i for i, x in enumerate(d["genes"])}
    for k, (ax, gene) in enumerate(zip(slots, KNOWN)):
        if gene not in idx:
            ax.set_axis_off()
            continue
        i = idx[gene]
        for j, m in enumerate(AXES):
            if not bool(g.at[gene, f"used_{m}"]):
                continue
            y = F[i, :, j]
            y = (y - y.min()) / (y.max() - y.min()) if y.max() > y.min() else y * 0
            ax.plot(u, y, color=AXC[m], lw=1.3, label=m)
            uh = g.at[gene, f"u_half_{m}"]
            if np.isfinite(uh):
                ax.axvline(uh, color=AXC[m], lw=0.7, ls=":")
        lag = g.at[gene, "lag_D"]
        ax.set_title(f"$\\it{{{gene}}}$ (HS), lag D {lag:+.2f}" if np.isfinite(lag) else f"$\\it{{{gene}}}$",
                     fontsize=LAB - 1, pad=2)
        ax.set_ylim(-0.05, 1.05), ax.set_xticks([0, 0.5, 1], ["0", "", "1"])
        ax.tick_params(labelsize=LAB - 1, length=2)
        ax.set_xlabel("$u$", fontsize=LAB, labelpad=0)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("fitted (min-max)", fontsize=LAB - 1)


def panel_lags(ax, sets):
    """g: cluster lag of D and P with respect to E (weighted median, 95% bootstrap CI), E-dominant clusters."""
    rows = []
    for lin_name, d in sets:
        cl = d["cl"]
        for c in cluster_order(cl):
            if cl.at[c, "dominant_axis"] == "E":
                rows.append((f"{lin_name} c{c} {cluster_label(cl.loc[c])}", cl.loc[c]))
    for i, (name, r) in enumerate(rows):
        for dy, m in ((-0.15, "D"), (0.15, "P")):
            v, lo, hi = r[f"median_lag_{m}"], r[f"lag_{m}_ci_low"], r[f"lag_{m}_ci_high"]
            ax.plot([lo, hi], [i + dy] * 2, color=AXC[m], lw=1.2)
            ax.plot(v, i + dy, "o", ms=3.5, color=AXC[m], label=m if i == 0 else None)
    ax.axvline(0, color="0.5", lw=0.6, ls="--")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=LAB - 1)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("lag w.r.t. E ($u^m_{1/2} - u^E_{1/2}$)", fontsize=LAB)
    ax.tick_params(labelsize=LAB - 1, length=2)
    ax.legend(fontsize=LAB - 1, frameon=False, loc="upper right", handletextpad=0.1, borderaxespad=0.2)


def panel_cell_cycle(ax, sets):
    """h: amplitude (range of the noise-scaled curve) of cell-cycle genes per axis, all lineages."""
    vals = {m: [] for m in AXES}
    for _, d in sets:
        g = d["g"]
        for gene in CELL_CYCLE:
            if gene in g.index:
                for m in AXES:
                    if bool(g.at[gene, f"used_{m}"]):
                        vals[m].append(float(g.at[gene, f"range_z_{m}"]))
    rng = np.random.default_rng(0)
    for j, m in enumerate(AXES):
        v = np.asarray(vals[m])
        if v.size:
            ax.scatter(j + rng.uniform(-0.18, 0.18, v.size), v, s=5, color=AXC[m], alpha=0.7, lw=0)
            ax.plot([j - 0.28, j + 0.28], [np.median(v)] * 2, color="0.15", lw=1.4)
    ax.set_xticks(range(3), AXES), ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("amplitude (noise SD)", fontsize=LAB)
    ax.set_title("cell-cycle genes", fontsize=LAB, pad=2)
    ax.tick_params(labelsize=LAB - 1, length=2)
    ax.set_yscale("log")


METRICS = (("u_half", "half-change point $u_{1/2}$", AXES, (0, 1)),
           ("width", "width $u_{0.9} - u_{0.1}$", AXES, (0, 1)),
           ("return", "return", AXES, (-0.2, 1.5)),
           ("lag", "paired lag", ("P", "D"), (-1, 1)))


def panel_distributions(axs, d):
    """e: distribution over the genes of the lineage of each timing descriptor, per axis (genes in which the
    axis is tested; violins, white dot: median)."""
    g = d["g"]
    for ax, (key, title, mods, lim) in zip(axs, METRICS):
        data, cols = [], []
        for m in mods:
            col = f"{key}_{m}"
            ok = g[f"used_{m}"].to_numpy() & (g["used_E"].to_numpy() if key == "lag" else True)
            v = g.loc[ok, col].astype(float).dropna().to_numpy()
            data.append(np.clip(v, *lim)), cols.append(AXC[m])
        parts = ax.violinplot(data, positions=range(len(data)), widths=0.8, showextrema=False)
        for body, c in zip(parts["bodies"], cols):
            body.set_facecolor(c), body.set_edgecolor("none"), body.set_alpha(0.55)
        for i, v in enumerate(data):
            ax.plot(i, np.median(v), "o", ms=3, color="white", mec="0.15", mew=0.6)
        if key == "lag":
            ax.axhline(0, color="0.5", lw=0.6, ls="--")
        ax.set_xticks(range(len(mods)), mods, fontsize=LAB - 1)
        for t, m in zip(ax.get_xticklabels(), mods):
            t.set_color(AXC[m])
        ax.set_ylim(*lim), ax.tick_params(labelsize=LAB - 1, length=2)
        ax.set_title(title, fontsize=LAB - 1, pad=2)
        ax.grid(axis="y", color="0.93", lw=0.5), ax.set_axisbelow(True)


TIMING = (("u_half", "$u_{1/2}$", (0, 1)), ("width", "width", (0, 1)), ("return", "return", (-0.2, 1.2)),
          ("lag", "lag vs E", (-0.45, 0.35)))


def panel_timing(axs, d, order):
    """e: timing descriptors per HS cluster: for each descriptor (half-change point, width, return) and axis,
    median (dot) and interquartile range (bar) over the genes of the cluster in which the axis is tested; on
    top, the share of the cluster's genes in which E is tested."""
    g = d["g"]
    labels = g["cluster"].to_numpy()
    for r, (ax, (key, ylab, lim)) in enumerate(zip(axs, TIMING)):
        for k, c in enumerate(order):
            if key == "lag":                                            # cluster lag, weighted median + 95% CI
                r_ = d["cl"].loc[c]
                for dx, m in zip((0.0, 0.22), ("P", "D")):
                    ax.plot([k + dx] * 2, [r_[f"lag_{m}_ci_low"], r_[f"lag_{m}_ci_high"]], color=AXC[m], lw=1.1)
                    ax.plot(k + dx, r_[f"median_lag_{m}"], "o", ms=3, color=AXC[m])
                continue
            for dx, m in zip((-0.22, 0.0, 0.22), AXES):
                ok = (labels == c) & g[f"used_{m}"].to_numpy()
                v = g.loc[ok, f"{key}_{m}"].astype(float).dropna().to_numpy()
                if v.size < 5:
                    continue
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([k + dx] * 2, [max(q1, lim[0]), min(q3, lim[1])], color=AXC[m], lw=1.1)
                ax.plot(k + dx, np.clip(med, *lim), "o", ms=3, color=AXC[m])
            if r == 0:
                share = float(np.mean(g.loc[labels == c, "used_E"]))
                ax.text(k, lim[1] + 0.05, f"E {100 * share:.0f}%", ha="center", va="bottom",
                        fontsize=LAB - 1.5, color=AXC["E"])
        ax.set_xlim(-0.5, len(order) - 0.5), ax.set_ylim(*lim)
        if key == "lag":
            ax.axhline(0, color="0.5", lw=0.6, ls="--")
        ax.set_ylabel(ylab, fontsize=LAB - 1)
        ax.tick_params(labelsize=LAB - 1, length=2)
        ax.grid(axis="y", color="0.93", lw=0.5), ax.set_axisbelow(True)
        if r < len(axs) - 1:
            ax.set_xticks(range(len(order)), [])
        else:
            ax.set_xticks(range(len(order)), [f"c{c} {cluster_label(d['cl'].loc[c])}" for c in order],
                          fontsize=LAB - 1)


TYPES = ("E-up", "E-down", "D-up", "D-down", "P-down")
TYPE_LABEL = {"E-up": "E\u2191", "E-down": "E\u2193", "D-up": "D\u2191", "D-down": "D\u2193", "P-down": "P\u2193"}


def gene_types(d):
    t = (d["cl"]["dominant_axis"].astype(str) + "-" + d["cl"]["dominant_direction"].astype(str))
    return d["g"]["cluster"].map(t)


def panel_concordance(ax, hs, irs):
    """g (left): cluster type of the genes selected in both lineages, HS type (rows) x IRS type (columns),
    share of the row; title: share of genes with the same type and the share expected by chance."""
    th, ti = gene_types(hs), gene_types(irs)
    shared = th.index.intersection(ti.index)
    M = pd.crosstab(th[shared], ti[shared]).reindex(index=TYPES, columns=TYPES, fill_value=0)
    same = np.trace(M.to_numpy()) / M.to_numpy().sum()
    chance = float((M.sum(1) * M.sum(0)).sum() / M.to_numpy().sum() ** 2)
    R = M.div(M.sum(1), axis=0).to_numpy()
    ax.imshow(R, cmap="Greys", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(R):
        ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=LAB - 2,
                color="white" if v > 0.5 else "0.2")
    lab = [TYPE_LABEL[t] for t in TYPES]
    ax.set_xticks(range(5), lab, fontsize=LAB - 1.5), ax.set_yticks(range(5), lab, fontsize=LAB - 1.5)
    ax.set_xlabel("IRS cluster", fontsize=LAB - 1, labelpad=1), ax.set_ylabel("HS cluster", fontsize=LAB - 1)
    ax.tick_params(length=0)
    kappa = (same - chance) / (1 - chance)                             # Cohen's kappa on the counts
    print(f"cross-lineage agreement: p_o {same:.4f}, p_e {chance:.4f}, kappa {kappa:.4f}")
    ax.set_title(f"{len(shared):,} shared genes, Cohen's $\\kappa$ = {kappa:.2f}", fontsize=LAB - 1.5, pad=2)


LINEAGE_MARKERS = ("Foxn1", "Wnt3", "Hr", "Krt35", "Krt28", "Lef1", "Trps1", "Gata3", "Cux1")


def panel_lineage_markers(ax, sets):
    """h: known hair-shaft and IRS markers along each lineage: fitted expression curve (min-max scaled) and the
    cluster the gene is assigned to (cluster, dominant axis and direction); '-': gene not selected along the
    lineage; 'n.t.': expression not tested."""
    for j, (name, d) in enumerate(sets):
        idx = {g: i for i, g in enumerate(d["genes"])}
        for i, gene in enumerate(LINEAGE_MARKERS):
            x0, y0 = j * 2.0, len(LINEAGE_MARKERS) - 1 - i
            if gene not in idx:
                ax.text(x0 + 0.5, y0 + 0.4, "\u2013", ha="center", va="center", fontsize=LAB - 1, color="0.5")
                continue
            c = d["g"].at[gene, "cluster"]
            ax.text(x0 + 1.08, y0 + 0.4, f"c{c} {cluster_label(d['cl'].loc[c])}", ha="left", va="center",
                    fontsize=LAB - 2, color="0.25")
            if not bool(d["g"].at[gene, "used_E"]):
                ax.text(x0 + 0.5, y0 + 0.4, "n.t.", ha="center", va="center", fontsize=LAB - 2, color="0.5")
                continue
            y = d["F"][idx[gene], :, AXES.index("E")]
            y = (y - y.min()) / (y.max() - y.min()) if y.max() > y.min() else y * 0
            ax.plot(x0 + d["u"], y0 + 0.1 + 0.7 * y, color=AXC["E"], lw=1.1)
        ax.text(j * 2.0 + 0.8, len(LINEAGE_MARKERS) + 0.05, name, ha="center", va="bottom", fontsize=LAB - 1)
    ax.set_yticks([len(LINEAGE_MARKERS) - 1 - i + 0.45 for i in range(len(LINEAGE_MARKERS))],
                  LINEAGE_MARKERS, fontsize=LAB - 1.5, fontstyle="italic")
    ax.set_xticks([])
    ax.set_xlim(-0.1, len(sets) * 2.0 - 0.1), ax.set_ylim(-0.1, len(LINEAGE_MARKERS) + 0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=1)
    for y in (len(LINEAGE_MARKERS) - 4.05, len(LINEAGE_MARKERS) - 5.05, len(LINEAGE_MARKERS) - 7.05):
        ax.axhline(y, color="0.85", lw=0.5)


def figure(root, dataset, tool, out):
    mdata = md.read_h5mu(os.path.join(root, f"greta_input_{tool}.h5mu"))
    with open(os.path.join(root, "root.json")) as fh:
        root_cell = json.load(fh)["root"]
    if root_cell not in mdata.obs_names:
        raise KeyError(f"root cell {root_cell} is not among the cells of greta_input_{tool}.h5mu")
    colours = {str(k): v for k, v in dict(mdata.uns["terminal_states"]).items()}
    ct = mdata.obs["celltype"].astype(str)
    order = list(mdata.obs.groupby(ct, observed=True)["pseudotime"].median().sort_values().index)
    scaled, panel = marker_means(root, dataset, order)

    fig = plt.figure(figsize=PAGE)
    W, H = PAGE
    top, h = 0.35, 1.15                                               # inches from the top; panel height
    y = 1 - (top + h) / H

    def axes(left, width):
        return fig.add_axes([left / W, y, width / W, h / H])

    a = axes(0.45, 1.6)
    b = axes(3.25, 0.85)
    c = axes(4.85, 2.5)
    panel_fates(a, mdata, root_cell, colours, LINEAGE.get(dataset, {}))
    panel_violins(b, mdata, order, CELLTYPE.get(dataset, {}), colours)
    panel_markers(fig, c, scaled, panel, CELLTYPE.get(dataset, {}))
    for ax, s, dx in ((a, "a", 0.35), (b, "b", 0.8), (c, "c", 0.8)):
        letter(fig, ax, s, dx)

    def at(top_in, h_in, left_in, w_in):
        return fig.add_axes([left_in / W, 1 - (top_in + h_in) / H, w_in / W, h_in / H])

    hs, irs = load_set(root, dataset, tool, HS), load_set(root, dataset, tool, IRS)
    names = LINEAGE.get(dataset, {})
    # row 2: median portraits of the HS clusters in three planes (d), descriptor distributions (e)
    t2, sq, gap = 2.38, 0.5, 0.16
    n_cl = len(hs["cl"])
    grid = [[at(t2 + i * (sq + gap), sq, 0.75 + j * (sq + 0.38), sq) for j in range(n_cl)]
            for i in range(len(PLANES))]
    order = panel_medoids(fig, grid, hs)
    hgt = len(PLANES) * sq + (len(PLANES) - 1) * gap
    th = (hgt - 3 * 0.1) / 4
    es = [at(t2 + 0.05 + r * (th + 0.1), th, 6.05, 2.3) for r in range(len(TIMING))]
    panel_timing(es, hs, order)
    e = es[0]
    slots = grid[0]
    hs_name = "HS"
    # row 3: known regulators (f), cluster lags (g), cell-cycle control (h)
    t3, h3 = 4.72, 0.75
    x3 = 1.3                                                        # row 3 (f, g, h) centred on the page
    fs = [at(t3, h3, x3 + i * 1.3, 1.1) for i in range(len(KNOWN))]
    panel_known(fs, hs)
    h_ax = [plt.Line2D([], [], color=AXC[m], lw=1.5) for m in AXES] + \
        [plt.Line2D([], [], color="0.4", lw=0.8, ls=":")]
    x_mid = (fs[0].get_position().x0 + fs[-1].get_position().x1) / 2
    fig.legend(h_ax, ["E expression", "P promoter", "D distal", "$u_{1/2}$"], loc="upper center", ncol=4,
               bbox_to_anchor=(x_mid, 1 - (t3 + h3 + 0.27) / H), frameon=False, fontsize=LAB - 1,
               handlelength=1.3, columnspacing=0.9, borderaxespad=0)
    g = at(t3, h3, x3 + 2.4 + 0.95, h3)
    panel_concordance(g, hs, irs)
    hm = at(t3 - 0.02, h3 + 0.4, x3 + 2.4 + 0.95 + h3 + 0.85, 1.45)
    panel_lineage_markers(hm, [("HS", hs), ("IRS", irs)])
    for ax, s, dx in ((slots[0], "d", 0.35), (e, "e", 0.5), (fs[0], "f", 0.45), (g, "g", 0.55), (hm, "h", 0.55)):
        letter(fig, ax, s, dx)
    stem = os.path.join(out, f"figure_{dataset}_ti_{tool}")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300)          # rasterised layers at >= 300 dpi
        print("saved", f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="<output>/<dataset>")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tool", default="cellrank", choices=sorted(TOOL))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    figure(a.root, a.dataset, a.tool, a.out)


if __name__ == "__main__":
    main()
