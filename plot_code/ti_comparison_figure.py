"""
Comparison of the CellRank and Palantir trajectory inference on one dataset, from their outputs only
(one figure at the width of the text block):

    a  pseudotime of every cell, CellRank vs Palantir, coloured by the CellRank most likely fate;
       Kendall tau and Spearman rho
    b  most likely fate probability of each cell, per tool (share of cells above 0.9)
    c  lineage domain per lineage: cells n_l, effective size n_eff and retained mass
    d  selected genes with a 3D portrait per lineage: CellRank only, shared, Palantir only (Jaccard)
    e  cluster correspondence on shared genes: CellRank cluster x Palantir cluster, share of the CellRank
       cluster (rows sum to 1), with ARI
    f  cluster lags of D and P with CellRank and Palantir, one row per cluster (each CellRank cluster matched
       to the Palantir cluster sharing most of its genes), with 95% bootstrap intervals

Saves <out>/figure_<dataset>_ti_comparison.svg / .pdf.

    python plot_code/ti_comparison_figure.py --root <output>/share_seq --out <output>/share_seq/lineage_figures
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
from scipy.stats import kendalltau, spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
PAGE = (6.22, 8.3)       # text block of the SCITEPRESS template, leaving room for the caption
TOOL = {"cellrank": ("CellRank", "#4c72b0"), "palantir": ("Palantir", "#dd8452")}
DATASETS = ("share_seq", "10x_genomics")
NICE = {"share_seq": {"Hair_Shaft_cuticle.cortex": "Hair Shaft", "TAC_2": "TAC-2 (IRS)"}}
SHORT = {"Hair Shaft": "HS", "TAC-2 (IRS)": "IRS"}
FATES = ("#55a868", "#8172b3", "#c44e52", "#937860", "#da8bc3")     # lineage colours, in name order
SUMMARY = []                                                      # (key, value) rows of <stem>_summary.tsv
CLU = plt.get_cmap("tab10").colors
RUN = dict(domain="lineage_domain/alpha0.1_K20_beta10_qlo0.01_qhi0.99",
           clusters="clusters/*/*/*/*pvgene*/*centremean*/l2/kmedoids*",
           evaluation="evaluation/*/*/*/*pvgene*/*centremean*/l2/kmedoids*/*ampw*")


def lineages(root, dataset):
    """{tool: [(lineage code, name in the membership table, display name)]} of the adequate lineages."""
    d = pd.read_csv(os.path.join(stage(root, "domain"), "domain.tsv"), sep="\t")
    d = d[d.adequate.astype(str).str.lower().eq("true")]
    out = {}
    for t in TOOL:
        rows = [(c[len(f"{dataset}-{t}-"):], raw) for c, raw in zip(d[d.tool == t].code, d[d.tool == t].lineage)]
        out[t] = sorted(((lin, raw, NICE.get(dataset, {}).get(lin, raw)) for lin, raw in rows), key=lambda x: x[2])
    return out


def fate_colours(by_tool):
    names = sorted({nice for v in by_tool.values() for _, _, nice in v})
    return {n: FATES[i % len(FATES)] for i, n in enumerate(names)}


def stage(root, name):
    found = glob.glob(os.path.join(root, RUN[name]))
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: expected one run folder, found {found}")
    return found[0]


def letter(ax, s, x=-0.12, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def panel_pseudotime(ax, root, lineages, fate_col):
    pt = {t: pd.read_csv(os.path.join(root, f"pseudotime_{t}.csv"), header=None, index_col=0)[1] for t in TOOL}
    cells = pt["cellrank"].index.intersection(pt["palantir"].index)
    m = pd.read_csv(os.path.join(root, "membership_cellrank.csv"), index_col=0).reindex(cells)
    fate = m.idxmax(axis=1).map({raw: nice for _, raw, nice in lineages})
    for f, col in ((n, fate_col[n]) for _, _, n in lineages):
        k = (fate == f).to_numpy()
        ax.scatter(pt["cellrank"][cells][k], pt["palantir"][cells][k], s=1.2, color=col, alpha=0.5, lw=0,
                   label=f, rasterized=True)
    tau = kendalltau(pt["cellrank"][cells], pt["palantir"][cells])[0]
    rho = spearmanr(pt["cellrank"][cells], pt["palantir"][cells])[0]
    ax.set_xlabel("CellRank pseudotime"); ax.set_ylabel("Palantir pseudotime")
    ax.set_title(f"pseudotime of {len(cells):,} cells\nKendall τ = {tau:.2f}, Spearman ρ = {rho:.2f}", fontsize=7)
    SUMMARY.extend([("n_cells_common", len(cells)), ("kendall_tau", tau), ("spearman_rho", rho)])
    ax.legend(title="CellRank most likely fate", fontsize=5.5, title_fontsize=5.5, markerscale=5, frameon=False,
              loc="upper left")
    letter(ax, "a")


def panel_fate(ax, root):
    mem = {t: pd.read_csv(os.path.join(root, f"membership_{t}.csv"), index_col=0) for t in TOOL}
    lo = 1 / max(m.shape[1] for m in mem.values())
    bins = np.linspace(lo, 1, 34)
    for t, (name, col) in TOOL.items():
        m = mem[t]
        p = m.div(m.sum(axis=1), axis=0).max(axis=1)
        SUMMARY.extend([(f"{t}_n_lineages", m.shape[1]), (f"{t}_frac_fate_gt_0.9", float(np.mean(p > 0.9)))])
        ax.hist(p, bins=bins, color=col, alpha=0.55, label=f"{name}: {np.mean(p > 0.9):.0%} of cells > 0.9")
    ax.axvline(0.9, color="0.3", lw=0.6)
    ax.set_xlim(lo - 0.02, 1.02)
    ax.set_xlabel("most likely fate probability"); ax.set_ylabel("cells")
    ax.set_title("confidence of the fate assignment", fontsize=7)
    ax.legend(fontsize=5.5, frameon=False, loc="upper center")
    letter(ax, "b")


def panel_domain(ax, root, lineages):
    d = pd.read_csv(os.path.join(stage(root, "domain"), "domain.tsv"), sep="\t")
    x = np.arange(len(lineages))
    for j, (t, (name, col)) in enumerate(TOOL.items()):
        sub = d[d.tool == t].set_index("lineage")
        for i, (_, raw, nice) in enumerate(lineages):
            if raw not in sub.index:
                continue
            r = sub.loc[raw]
            SUMMARY.extend([(f"{t}_{nice}_{k}", r[k]) for k in ("n_cells", "n_eff", "retained_mass")])
            xx = x[i] + (j - 0.5) * 0.38
            ax.bar(xx, r.n_cells, width=0.36, color=col, alpha=0.35)
            ax.bar(xx, r.n_eff, width=0.36, color=col, alpha=0.95)
            ax.text(xx, r.n_cells + 80, f"{r.retained_mass:.1%}", ha="center", fontsize=5.2, rotation=90, va="bottom")
    ax.set_xticks(x, [nice for _, _, nice in lineages])
    # headroom so the legend (upper right) sits above the rotated retained-mass labels of the tallest bars
    ax.set_ylabel("cells"); ax.set_ylim(0, d.n_cells.max() * 1.5)
    ax.set_title("lineage domain: cells $n_l$ (light), effective size $n_{eff}$ (dark);\nlabels = retained mass",
                 fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in TOOL.values()]
    ax.legend(handles, [n for n, _ in TOOL.values()], fontsize=5.5, frameon=False, loc="upper right", ncol=2)
    letter(ax, "c")


def genes_and_labels(root, dataset, tool, lin):
    obs = ad.read_h5ad(os.path.join(stage(root, "clusters"), f"{dataset}-{tool}-{lin}__3d.h5ad")).obs
    return obs["cluster"].astype(int)


def panel_genes(ax, labels, lineages):
    x = np.arange(len(lineages))
    sets = {lin: (set(labels[("cellrank", lin)].index), set(labels[("palantir", lin)].index)) for lin, _, _ in lineages}
    thin = 0.08 * max(len(a | b) for a, b in sets.values())   # segments too thin to hold their label inside
    for i, (lin, _, nice) in enumerate(lineages):
        a, b = sets[lin]
        parts = (len(a - b), len(a & b), len(b - a))
        cols = (TOOL["cellrank"][1], "0.55", TOOL["palantir"][1])
        bottom = 0
        for v, c in zip(parts, cols):
            ax.bar(x[i], v, bottom=bottom, color=c, width=0.6, alpha=0.85)
            if v >= thin:
                ax.text(x[i], bottom + v / 2, f"{v:,}", ha="center", va="center", fontsize=5.5, color="white")
            else:   # beside the bar, in the colour of the segment
                ax.text(x[i] + 0.33, bottom + v / 2, f"{v:,}", ha="left", va="center", fontsize=5.5, color=c)
            bottom += v
        ax.text(x[i], bottom + 0.012 * ax.get_ylim()[1] + 10, f"Jaccard {len(a & b) / len(a | b):.2f}", ha="center",
                fontsize=5.5)
        SUMMARY.extend([(f"{nice}_genes_cellrank_only", parts[0]), (f"{nice}_genes_shared", parts[1]),
                        (f"{nice}_genes_palantir_only", parts[2]), (f"{nice}_jaccard", len(a & b) / len(a | b))])
    ax.set_xticks(x, [nice for _, _, nice in lineages]); ax.set_ylabel("genes")
    ax.set_xlim(-0.5, len(lineages) - 0.5 + 0.15)   # room for the labels beside the last bar
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (TOOL["cellrank"][1], "0.55", TOOL["palantir"][1])]
    ax.legend(handles, ["CellRank only", "shared", "Palantir only"], fontsize=5.5, frameon=False, loc="upper right",
              ncol=3, bbox_to_anchor=(1, 1.02))
    ax.set_title("selected genes with a 3D portrait", fontsize=7)
    letter(ax, "d")


def contingency(ax, cr, pa, nice):
    g = cr.index.intersection(pa.index)
    tab = pd.crosstab(cr[g], pa[g])
    frac = tab.div(tab.sum(axis=1), axis=0)
    ax.imshow(frac.to_numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(frac.shape[0]):
        for j in range(frac.shape[1]):
            v = frac.iat[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=5.2, color="white" if v > 0.5 else "k")
    ax.set_xticks(range(frac.shape[1]), [f"c{c}" for c in frac.columns], fontsize=6)
    ax.set_yticks(range(frac.shape[0]), [f"c{c}" for c in frac.index], fontsize=6)
    ax.set_xlabel("Palantir cluster", fontsize=6); ax.set_ylabel("CellRank cluster", fontsize=6)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ari = adjusted_rand_score(cr[g], pa[g])
    ax.set_title(f"{nice}\n{len(g):,} shared genes, ARI {ari:.2f}", fontsize=7)
    diag = frac.max(axis=1)
    SUMMARY.extend([(f"{nice}_ari", ari), (f"{nice}_k_cellrank", frac.shape[0]), (f"{nice}_k_palantir", frac.shape[1]),
                    (f"{nice}_matched_share_min", diag.min()), (f"{nice}_matched_share_max", diag.max())])
    return frac


def panel_lags(fig, spec, root, dataset, lineages, matches, fate_col, out_rows):
    """One row per cluster (CellRank cluster and its matched Palantir cluster), one column per chromatin axis:
    cluster lag with CellRank (blue) and Palantir (orange) with 95% bootstrap intervals."""
    rows = []
    for lin, _, nice in lineages:
        an = {t: pd.read_csv(os.path.join(stage(root, "evaluation"), f"{dataset}-{t}-{lin}__3d_clusters.tsv"),
                             sep="\t").set_index("cluster") for t in TOOL}
        short = SHORT.get(nice, nice)
        for c_cr, c_pa in matches[lin].items():
            a = an["cellrank"].loc[c_cr]
            clu = f"c{c_cr}" if c_cr == c_pa else f"c{c_cr}/c{c_pa}"
            rows.append((f"{short} {clu} · {a['dominant_axis']} {a['dominant_direction']}", nice,
                         {"cellrank": a, "palantir": an["palantir"].loc[c_pa]}))
            for t, r in rows[-1][2].items():
                out_rows.append(dict(lineage=nice, cluster_cellrank=c_cr, cluster_palantir=c_pa, tool=t,
                                     **{f"median_lag_{m}": r[f"median_lag_{m}"] for m in ("D", "P")},
                                     **{f"lag_{m}_ci_{b}": r[f"lag_{m}_ci_{b}"] for m in ("D", "P")
                                        for b in ("low", "high")}))
    y = np.arange(len(rows))[::-1].astype(float)
    sub = spec.subgridspec(1, 3, width_ratios=[0.3, 1, 1], wspace=0.08)
    lab = fig.add_subplot(sub[0, 0]); lab.axis("off"); lab.set_ylim(-0.6, len(rows) - 0.4)
    for yy, (text, nice, _) in zip(y, rows):
        lab.text(1.0, yy, text, ha="right", va="center", fontsize=6, color=fate_col[nice])
    letter(lab, "f", x=-0.05, y=1.03)
    for j, m in enumerate(("D", "P")):
        ax = fig.add_subplot(sub[0, j + 1])
        ax.axvspan(-0.45, 0, color="0.95", zorder=0)
        ax.axvline(0, color="0.5", lw=0.6, zorder=1)
        for yy, (_, nice, by_tool) in zip(y, rows):
            for k, (t, (name, col)) in enumerate(TOOL.items()):
                r = by_tool[t]
                v = r[f"median_lag_{m}"]
                if pd.isna(v):
                    continue
                off = 0.17 if k == 0 else -0.17
                ax.errorbar(v, yy + off, xerr=[[v - r[f"lag_{m}_ci_low"]], [r[f"lag_{m}_ci_high"] - v]],
                            fmt="o", ms=3, color=col, elinewidth=0.8, capsize=0, zorder=3)
        prev = None
        for yy, (_, nice, _) in zip(y, rows):
            if prev is not None and nice != prev:
                ax.axhline(yy + 0.5, color="0.75", lw=0.5)
            prev = nice
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(-0.45, 0.4)
        ax.set_yticks(y, [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(rf"cluster lag $\bar\Delta^{m}_C$ of {m}", fontsize=6.5)
        ax.text(-0.43, len(rows) - 0.55, f"{m} before E", fontsize=5.5, color="0.35", va="top")
        ax.text(0.38, len(rows) - 0.55, f"{m} after E", fontsize=5.5, color="0.35", va="top", ha="right")
        ax.set_title(f"lag of {m} with respect to E", fontsize=7)
        if j == 1:
            handles = [plt.Line2D([], [], marker="o", ls="-", color=c, ms=3, lw=0.8) for _, c in TOOL.values()]
            ax.legend(handles, [n for n, _ in TOOL.values()], fontsize=6, frameon=True, loc="lower left",
                      framealpha=0.9, edgecolor="none")


def figure(root, dataset, out):
    by_tool = lineages(root, dataset)
    fate_col = fate_colours(by_tool)
    union = sorted({x for v in by_tool.values() for x in v}, key=lambda x: x[2])
    pal = {lin for lin, _, _ in by_tool["palantir"]}
    shared = [x for x in by_tool["cellrank"] if x[0] in pal]          # lineages found by both tools
    SUMMARY.clear()
    fig = plt.figure(figsize=PAGE)
    gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 0.8, 1.9], hspace=0.48, top=0.96, bottom=0.05, left=0.1, right=0.98)
    top = gs[0].subgridspec(1, 2, wspace=0.35)
    panel_pseudotime(fig.add_subplot(top[0, 0]), root, by_tool["cellrank"], fate_col)
    panel_fate(fig.add_subplot(top[0, 1]), root)
    mid = gs[1].subgridspec(1, 2, wspace=0.3)
    panel_domain(fig.add_subplot(mid[0, 0]), root, union)
    labels = {(t, lin): genes_and_labels(root, dataset, t, lin) for t in TOOL for lin, _, _ in shared}
    panel_genes(fig.add_subplot(mid[0, 1]), labels, shared)
    bot = gs[2].subgridspec(2, 3, height_ratios=[1, 2.4], hspace=0.55, wspace=0.45)
    matches = {}
    for k, (lin, _, nice) in enumerate(shared):
        ax = fig.add_subplot(bot[0, k])
        frac = contingency(ax, labels[("cellrank", lin)], labels[("palantir", lin)], nice)
        matches[lin] = frac.idxmax(axis=1).to_dict()
        if k == 0:
            letter(ax, "e", x=-0.35, y=1.15)
    lag_rows = []
    panel_lags(fig, bot[1, :], root, dataset, shared, matches, fate_col, lag_rows)
    stem = os.path.join(out, f"figure_{dataset}_ti_comparison")
    pd.DataFrame(SUMMARY, columns=["key", "value"]).to_csv(f"{stem}_summary.tsv", sep="\t", index=False)
    pd.DataFrame(lag_rows).to_csv(f"{stem}_lags.tsv", sep="\t", index=False)
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300)
        print("saved", f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="share_seq", choices=DATASETS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    figure(args.root, args.dataset, args.out)


if __name__ == "__main__":
    main()
