"""
Figures (sized to the text block of the paper, 6.22 x 6.7 in, included at 1:1) of the L2 k-medoids clusters of one lineage (and trajectory tool), genes with an
enhancer link. Each cluster takes two lines, at most CLUSTERS_PER_PAGE clusters per page (a lineage with
more clusters is split over several pages, suffix _1, _2, ...).

    header   cluster C, descriptive name, |C| (screened genes), mean Jaccard to subsampling,
             s^m_C (share of genes with axis m), A^m_C (share of amplitude), medoid
    line 1   medoid portrait (black; dot = start, arrow = end) over 30 member portraits: 3D, then the
             D-E, P-D and P-E projections
    line 2   distributions over the genes of C, notation of Appendix D:
             d^m (amplitude-weighted share going up; label = weighted majority and its share),
             u*, u_1/2, W, R (weighted boxes 25-75%, whiskers 5-95%; label = med_w of the cluster),
             order of events (four most frequent; label = top order and its share),
             Delta^m (paired lags; black bar and label = cluster lag bar-Delta^m_C with 95% interval)

The page title reports the lineage ARI to gene subsampling (mean +- SD). All cluster values are read
from the evaluation outputs.

Saves <out>/figure_<dataset>_<tool>_<lineage>[_<page>].svg / .pdf (text kept as text).

    python plot_code/lineage_figure.py --root <output>/share_seq --out <output>/share_seq/lineage_figures
"""
from __future__ import annotations

import argparse
import glob
import os

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
PAGE = (6.22, 6.7)        # text block of the SCITEPRESS template, leaving room for the caption
AX = ("E", "P", "D")
COL = {"E": "#b23a3a", "P": "#b07a12", "D": "#2b5fa6"}
CLU = plt.get_cmap("tab10").colors
VIEWS = (("E", "D"), ("D", "P"), ("E", "P"))
N_MEMBERS = 30
CLUSTERS_PER_PAGE = 2
DATASETS = ("share_seq", "10x_genomics")
# display names; any other lineage keeps the name given by the membership table
NICE = {"share_seq": {"Hair_Shaft_cuticle.cortex": "Hair Shaft", "TAC_2": "TAC-2 (IRS)"}}
DOMAIN = "lineage_domain/alpha0.1_K20_beta10_qlo0.01_qhi0.99/domain.tsv"
RUN = dict(portraits="*/*/*/*pvgene*/*centremean*", clusters="*/*/*/*pvgene*/*centremean*/l2/kmedoids*",
           evaluation="*/*/*/*pvgene*/*centremean*/l2/kmedoids*/*ampw*")
LABEL = dict(fontsize=5.5, ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
MED = r"$\mathrm{med}_w$"


def lineages(root: str, dataset: str, tool: str) -> list:
    """(lineage code, display name) of every adequate lineage of the tool, from the lineage-domain table."""
    d = pd.read_csv(os.path.join(root, DOMAIN), sep="\t")
    d = d[(d.tool == tool) & d.adequate.astype(str).str.lower().eq("true")]
    out = []
    for code, name in zip(d.code, d.lineage):
        lin = code[len(f"{dataset}-{tool}-"):]
        out.append((lin, NICE.get(dataset, {}).get(lin, name)))
    return sorted(out, key=lambda x: x[1])


def stage(root: str, name: str) -> str:
    found = glob.glob(os.path.join(root, name, RUN[name]))
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: expected one run folder, found {found}")
    return found[0]


def load(root, dataset, tool, lin):
    sid = f"{dataset}-{tool}-{lin}__3d"
    a = ad.read_h5ad(os.path.join(stage(root, "portraits"), f"{sid}.h5ad"))
    u = np.asarray(a.uns["u_grid"], float)
    X = np.asarray(a.X, float).reshape(a.n_obs, 3, len(u)).transpose(0, 2, 1)
    genes = pd.Index(a.obs_names).astype(str)
    cl = ad.read_h5ad(os.path.join(stage(root, "clusters"), f"{sid}.h5ad")).obs
    labels = cl["cluster"].astype(int).reindex(genes).to_numpy()
    medoids = {int(c): g for g, c in cl.loc[cl["is_medoid"].astype(bool), "cluster"].astype(int).items()}
    g = pd.read_csv(os.path.join(stage(root, "evaluation"), f"{sid}_genes.tsv"), sep="\t", index_col="gene")
    an = pd.read_csv(os.path.join(stage(root, "evaluation"), f"{sid}_clusters.tsv"), sep="\t").set_index("cluster")
    ev = pd.read_csv(os.path.join(stage(root, "evaluation"), "evaluation.tsv"), sep="\t").set_index("set")
    return dict(X=X, genes=genes, labels=labels, medoids=medoids, g=g, an=an,
                ari_mean=float(ev.loc[sid, "stability_mean_ari"]), ari_sd=float(ev.loc[sid, "stability_sd_ari"]))


def amp(gc, m):
    return np.where(gc[f"used_{m}"].astype(bool), gc[f"range_z_{m}"], 0.0)


def weighted_quantiles(x, w, qs):
    x, w = np.asarray(x, float), np.asarray(w, float)
    keep = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if keep.sum() < 5:
        return None
    x, w = x[keep], w[keep]
    o = np.argsort(x)
    x, c = x[o], np.cumsum(w[o]) / w.sum()
    return [x[min(np.searchsorted(c, q), len(x) - 1)] for q in qs]


def wbox(ax, y, x, w, colour, h=0.55):
    q = weighted_quantiles(x, w, (0.05, 0.25, 0.5, 0.75, 0.95))
    if q is None:
        ax.text(0.5, y, "n < 5", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=6, color="0.5")
        return
    ax.plot([q[0], q[4]], [y, y], color="0.35", lw=0.5, zorder=1)
    ax.add_patch(plt.Rectangle((q[1], y - h / 2), q[3] - q[1], h, facecolor=colour, alpha=0.55, edgecolor="0.3",
                               lw=0.4, zorder=2))
    ax.plot([q[2], q[2]], [y - h / 2, y + h / 2], color="k", lw=0.9, zorder=3)


def num(v, signed=False):
    if pd.isna(v):
        return "–"
    v = v if abs(v) >= 0.005 else 0.0
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def style(ax, title):
    ax.set_title(title, fontsize=6.8, pad=2)
    ax.tick_params(labelsize=5.5, length=2, pad=1)


def axis_panel(ax, gc, row, key, col, xlim, title):
    """Weighted boxes per axis, labelled with the cluster's weighted median."""
    for k, m in enumerate(AX):
        y = 2 - k
        wbox(ax, y, gc[f"{col}_{m}"], amp(gc, m), COL[m])
        ax.text(xlim[1], y + 0.3, num(row[f"{key}_{m}"]), color=COL[m], **LABEL)
    ax.set_yticks([2, 1, 0], list(AX), fontsize=7); ax.set_ylim(-0.6, 2.8); ax.set_xlim(*xlim)
    style(ax, title)


def cluster_block(fig, spec, c, d, lim, rng):
    X, labels, genes, g, row = d["X"], d["labels"], d["genes"], d["g"], d["an"].loc[c]
    idx = np.flatnonzero(labels == c)
    shown = idx if idx.size <= N_MEMBERS else np.sort(rng.choice(idx, N_MEMBERS, replace=False))
    med = d["medoids"].get(int(c))
    mi = genes.get_loc(med) if med in genes else None
    colour = CLU[(c - 1) % 10]
    gc = g.loc[genes[idx]]
    blk = spec.subgridspec(3, 1, height_ratios=[0.32, 1.25, 1.0], hspace=0.55)

    # header, notation of Appendix D
    head = fig.add_subplot(blk[0]); head.axis("off")
    s = "/".join(f"{row[f'share_used_{m}']:.0%}" for m in AX)
    a = "/".join(f"{row[f'amplitude_share_{m}']:.0%}" for m in AX)
    head.text(0, 1.0, f"c{c}  ·  {row['name']}", fontsize=7.5, fontweight="bold", va="top", transform=head.transAxes)
    head.text(0, 0.35, rf"$|C|$ = {int(row['size']):,} screened genes  ·  Jaccard {row['mean_jaccard']:.2f}  ·  "
                       rf"$m^*_C$ = {row['dominant_axis']}  ·  medoid $\it{{{med}}}$" + "\n" +
                       rf"$s^m_C$ (E/P/D) = {s}  ·  $A^m_C$ (E/P/D) = {a}",
              fontsize=6.3, va="top", transform=head.transAxes)

    # line 1: 3D portrait and projections
    l1 = blk[1].subgridspec(1, 4, width_ratios=[1.3, 1, 1, 1], wspace=0.4)
    ax = fig.add_subplot(l1[0], projection="3d")
    for i in shown:
        ax.plot(X[i, :, 0], X[i, :, 1], X[i, :, 2], color=colour, lw=0.4, alpha=0.3)
    if mi is not None:
        ax.plot(X[mi, :, 0], X[mi, :, 1], X[mi, :, 2], color="k", lw=1.4)
        ax.scatter(*X[mi, 0], color="k", s=8)
        ax.scatter(*X[mi, -1], color="k", marker=">", s=12)
    ax.set_xlim(*lim["E"]); ax.set_ylim(*lim["P"]); ax.set_zlim(*lim["D"])
    for setter, m in ((ax.set_xlabel, "E"), (ax.set_ylabel, "P"), (ax.set_zlabel, "D")):
        setter(m, labelpad=-10, fontsize=7)
    ax.tick_params(labelsize=0, length=0, pad=-4)
    ax.set_box_aspect(None, zoom=1.05)
    for v, (xa, ya) in enumerate(VIEWS):
        ax = fig.add_subplot(l1[1 + v])
        jx, jy = AX.index(xa), AX.index(ya)
        for i in shown:
            ax.plot(X[i, :, jx], X[i, :, jy], color=colour, lw=0.4, alpha=0.3)
        if mi is not None:
            ax.plot(X[mi, :, jx], X[mi, :, jy], color="k", lw=1.2)
            ax.scatter(X[mi, 0, jx], X[mi, 0, jy], color="k", s=7, zorder=3)
            ax.scatter(X[mi, -1, jx], X[mi, -1, jy], color="k", marker=">", s=10, zorder=3)
        ax.set_xlim(*lim[xa]); ax.set_ylim(*lim[ya])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True)); ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
        ax.set_xlabel(xa, fontsize=7, labelpad=0); ax.set_ylabel(ya, fontsize=7, labelpad=0)
        style(ax, f"{ya} vs {xa}")

    # line 2: distributions of the timing descriptors
    l2 = blk[2].subgridspec(1, 8, width_ratios=[1, 1, 1, 1, 1, 1.5, 0.35, 1.1], wspace=0.55)
    ax = fig.add_subplot(l2[0])
    for k, m in enumerate(AX):
        w = amp(gc, m)
        y = 2 - k
        if w.sum() > 0:
            up = float(w[gc[f"direction_{m}"].to_numpy(float) > 0].sum() / w.sum())
            ax.barh(y, up, color=COL[m], alpha=0.85, height=0.55)
            ax.barh(y, 1 - up, left=up, color=COL[m], alpha=0.22, height=0.55)
        maj = row.get(f"direction_majority_{m}")
        if pd.notna(maj) and str(maj):
            ax.text(1.0, y + 0.3, f"{maj} {row[f'direction_share_{m}']:.0%}", color=COL[m], **LABEL)
    ax.set_yticks([2, 1, 0], list(AX), fontsize=7); ax.set_ylim(-0.6, 2.8); ax.set_xlim(0, 1)
    style(ax, r"direction $d^m$")
    axis_panel(fig.add_subplot(l2[1]), gc, row, "median_u_peak", "u_peak", (0, 1), r"$u^*$")
    axis_panel(fig.add_subplot(l2[2]), gc, row, "median_u_half", "u_half", (0, 1), r"$u_{1/2}$")
    axis_panel(fig.add_subplot(l2[3]), gc, row, "median_width", "width", (0, 1), r"$W$")
    axis_panel(fig.add_subplot(l2[4]), gc, row, "median_return", "return", (-0.05, 2.05), r"$R$")

    ax = fig.add_subplot(l2[7])
    am = np.column_stack([amp(gc, m) for m in AX])
    w = np.where(am > 0, am, np.inf).min(axis=1)
    w = np.where(np.isfinite(w), w, 0.0)
    share = pd.Series(w, index=gc["order"].fillna("").astype(str).to_numpy()).groupby(level=0).sum()
    share = (share / share.sum()).sort_values(ascending=False).head(4)
    yy = np.arange(len(share))[::-1]
    ax.barh(yy, share.to_numpy(), color=colour, alpha=0.8, height=0.6)
    ax.set_yticks(yy, [s or "–" for s in share.index], fontsize=6, rotation=45, ha="right", rotation_mode="anchor")
    top = str(row["top_order"])
    for t, name in zip(ax.get_yticklabels(), share.index):
        if name == top:
            t.set_fontweight("bold")
    ax.text(1.0, 3.35, f"top {top} {row['top_order_frac']:.0%}", **LABEL)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, 3.8); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    style(ax, "order of events")
    ax.set_title("order of events", fontsize=6.8, pad=2, loc="right"); ax.set_title("")

    ax = fig.add_subplot(l2[5])
    for k, m in enumerate(("D", "P")):
        y = 1 - k
        wbox(ax, y, gc[f"lag_{m}"], np.minimum(amp(gc, "E"), amp(gc, m)), COL[m], 0.5)
        if pd.notna(row.get(f"lag_{m}_ci_low")):
            ax.plot([row[f"lag_{m}_ci_low"], row[f"lag_{m}_ci_high"]], [y, y], color="k", lw=2.0,
                    solid_capstyle="butt", zorder=4)
            ax.text(-0.85, y + 0.3, rf"$\bar\Delta^{m}_C$ = {num(row[f'median_lag_{m}'], True)}  "
                                    f"[{num(row[f'lag_{m}_ci_low'], True)}, {num(row[f'lag_{m}_ci_high'], True)}]",
                    color=COL[m], **{**LABEL, "ha": "left"})
    ax.set_yticks([1, 0], ["D", "P"], fontsize=7); ax.set_ylim(-0.45, 1.75); ax.set_xlim(-0.9, 0.9)
    ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5], ["−0.5", "", "0", "", "0.5"])
    style(ax, r"lag $\Delta^m$")


def figure(root, dataset, tool, lin, name, out):
    d = load(root, dataset, tool, lin)
    clusters = sorted(d["an"].index)
    X = d["X"]
    finite = X[np.isfinite(X).all(axis=(1, 2))]
    lim = {m: (finite[:, :, j].min() * 1.05, finite[:, :, j].max() * 1.05) for j, m in enumerate(AX)}
    rng = np.random.default_rng(0)
    pages = [clusters[i:i + CLUSTERS_PER_PAGE] for i in range(0, len(clusters), CLUSTERS_PER_PAGE)]
    nice = "CellRank" if tool == "cellrank" else "Palantir"
    for p, page in enumerate(pages, start=1):
        fig = plt.figure(figsize=PAGE)
        outer = fig.add_gridspec(CLUSTERS_PER_PAGE, 1, hspace=0.22, top=0.95, bottom=0.03, left=0.055, right=0.99)
        for k, c in enumerate(page):
            cluster_block(fig, outer[k], c, d, lim, rng)
        part = f" ({p}/{len(pages)})" if len(pages) > 1 else ""
        fig.suptitle(f"{name} lineage ({nice}){part} · subsampling ARI {d['ari_mean']:.2f} ± {d['ari_sd']:.2f}",
                     x=0.01, ha="left", y=0.995, fontsize=8, fontweight="bold")
        stem = os.path.join(out, f"figure_{dataset}_{tool}_{lin}" + (f"_{p}" if len(pages) > 1 else ""))
        for ext in ("svg", "pdf"):
            fig.savefig(f"{stem}.{ext}")
            print("saved", f"{stem}.{ext}")
        fig.savefig(f"{stem}.png", dpi=110)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="<output>/<dataset>")
    ap.add_argument("--dataset", default="share_seq", choices=DATASETS)
    ap.add_argument("--tool", nargs="+", default=["cellrank", "palantir"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for tool in args.tool:
        for lin, name in lineages(args.root, args.dataset, tool):
            figure(args.root, args.dataset, tool, lin, name, args.out)


if __name__ == "__main__":
    main()
