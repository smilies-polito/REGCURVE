"""
Where does each order of events concentrate? One panel per lineage.

For every order category o (columns, grouped by the number of axes in the order) and cluster c (rows):
    colour   log2(observed / expected), expected = n_o * n_c / N: above 0 the order is more frequent in
             the cluster than in the lineage as a whole
    number   share of the genes with order o that fall in cluster c (column %, sums to 100)
    box      over-representation significant (one-sided hypergeometric test, BH over all cells of
             the lineage, q < 0.05)
Top bars: number of genes with each order in the lineage. Orders with fewer than MIN_N genes are greyed.
Genes are counted, not weighted; genes with no described axis are left out.

Saves <out>/figure_<dataset>_<tool>_orders.svg/.pdf/.png

    python plot_code/order_figure.py --root <output>/share_seq --out <output>/share_seq/lineage_figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

import lineage_figure as lf  # noqa: E402

plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
WIDTH = 6.22
MIN_N = 20
ALPHA = 0.05
LIM = 2.5                     # colour limit, |log2 O/E|
GROUPS = ("one axis", "two axes", "three axes")
RANK = {"E": 0, "P": 1, "D": 2}
ROW_IN, BAR_IN, GAP_IN = 0.2, 0.42, 0.85


def n_axes(o: str) -> int:
    return len([c for c in o if c in RANK])


def sort_key(o: str):
    return (n_axes(o), "=" in o, [RANK.get(c, 3) for c in o if c in RANK])


def bh(p):
    p = np.asarray(p, float).ravel()
    o = np.argsort(p)
    q = p[o] * p.size / np.arange(1, p.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def table(d):
    g = d["g"].loc[d["genes"]].copy()
    g["cluster"] = d["labels"]
    g["order"] = g["order"].fillna("").astype(str)
    g = g[g.order != ""]
    n = g.groupby(["cluster", "order"]).size().unstack(fill_value=0)
    n = n[sorted(n.columns, key=sort_key)]
    N, nc, no = n.to_numpy().sum(), n.sum(axis=1).to_numpy()[:, None], n.sum(axis=0).to_numpy()[None, :]
    exp = nc * no / N
    with np.errstate(divide="ignore"):
        lr = np.log2(n.to_numpy() / exp)
    p = hypergeom.sf(n.to_numpy() - 1, N, no, nc)          # P(X >= observed)
    q = bh(p).reshape(p.shape)
    return n, lr, q


def panel(fig, spec, name, n, lr, q, an):
    cols = list(n.columns)
    k = [n_axes(o) for o in cols]
    total = n.sum(axis=0).to_numpy()
    sub = spec.subgridspec(2, 1, height_ratios=[BAR_IN, ROW_IN * len(n)], hspace=0.08)
    top, ax = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])

    top.bar(range(len(cols)), total, color=["0.45" if t >= MIN_N else "0.8" for t in total], width=0.75)
    top.set_xlim(-0.5, len(cols) - 0.5); top.set_xticks([])
    top.set_yscale("log"); top.set_ylim(1, total.max() * 4)
    top.tick_params(labelsize=5, length=2, pad=1)
    top.set_ylabel("genes", fontsize=5.5, labelpad=1)
    for s in ("top", "right"):
        top.spines[s].set_visible(False)
    for n_ax, gname in zip((1, 2, 3), GROUPS):
        js = [j for j, kk in enumerate(k) if kk == n_ax]
        if js:
            top.text((js[0] + js[-1]) / 2, total.max() * 3.8, gname, ha="center", va="top", fontsize=5.8,
                     color="#2b5fa6")
    top.text(0.01, 1.08, f"{name} lineage", transform=mtransforms.blended_transform_factory(
        fig.transFigure, top.transAxes), ha="left", va="bottom", fontsize=7.5, fontweight="bold")

    shown = np.where(total[None, :] >= MIN_N, np.clip(lr, -LIM, LIM), np.nan)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("0.93")
    im = ax.imshow(shown, aspect="auto", cmap=cmap, vmin=-LIM, vmax=LIM)
    colpct = n.to_numpy() / np.maximum(total[None, :], 1) * 100
    for i in range(len(n)):
        for j in range(len(cols)):
            if total[j] < MIN_N or n.iat[i, j] == 0:
                continue
            ax.text(j, i, f"{colpct[i, j]:.0f}", ha="center", va="center", fontsize=4.8,
                    color="white" if abs(shown[i, j]) > 1.6 else "black")
            if q[i, j] < ALPHA and lr[i, j] > 0:
                ax.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="black", lw=0.9))
    for j in range(1, len(cols)):
        if k[j] != k[j - 1]:
            for a in (ax, top):
                a.axvline(j - 0.5, color="#2b5fa6", lw=0.9)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", rotation_mode="anchor", fontsize=5.5)
    ax.set_yticks(range(len(n)), [f"c{c} · {an.loc[c, 'dominant_axis']} {an.loc[c, 'dominant_direction']} "
                                  f"· n={int(n.loc[c].sum()):,}" for c in n.index], fontsize=6)
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def figure(root, dataset, tool, out):
    data = []
    for lin, name in lf.lineages(root, dataset, tool):
        d = lf.load(root, dataset, tool, lin)
        data.append((name, *table(d), d["an"]))
    heights = [BAR_IN + ROW_IN * len(x[1]) for x in data]
    H = sum(heights) + GAP_IN * len(data) + 0.6
    fig = plt.figure(figsize=(WIDTH, H))
    gs = fig.add_gridspec(len(data), 1, height_ratios=heights, hspace=GAP_IN / np.mean(heights),
                          top=1 - 0.8 / H, bottom=0.45 / H, left=0.205, right=0.9)
    for k, x in enumerate(data):
        im = panel(fig, gs[k], *x)
    cax = fig.add_axes([0.925, 0.4, 0.015, 0.25])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("log2 observed / expected", fontsize=5.8, labelpad=2)
    cb.ax.tick_params(labelsize=5, length=2)
    nice = "CellRank" if tool == "cellrank" else "Palantir"
    fig.suptitle(f"Orders of events across clusters ({nice})", x=0.01, ha="left", y=0.995, fontsize=8,
                 fontweight="bold")
    fig.text(0.01, 1 - 0.3 / H,
             "colour: enrichment of the order in the cluster relative to the lineage; number: % of the genes "
             "with that order falling in the cluster;\nbox: over-represented (hypergeometric, BH q < 0.05); "
             f"bars: genes per order in the lineage (log scale); grey: fewer than {MIN_N} genes",
             fontsize=5.8, va="top")
    stem = os.path.join(out, f"figure_{dataset}_{tool}_orders")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}")
        print("saved", f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="share_seq", choices=lf.DATASETS)
    ap.add_argument("--tool", nargs="+", default=["cellrank", "palantir"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for tool in args.tool:
        figure(args.root, args.dataset, tool, args.out)


if __name__ == "__main__":
    main()
