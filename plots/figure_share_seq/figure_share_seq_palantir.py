"""
Robustness to the TI tool on SHARE-seq: CellRank vs Palantir (text-block width, one row).

    a  pseudotime of every cell with the two tools, coloured by the annotated cell type; Kendall tau
    b  selected genes with a portrait per lineage: CellRank only, shared, Palantir only (Jaccard on top)
    c  cluster type (dominant axis + direction) with CellRank (rows) and Palantir (columns) of the genes selected
       by both tools, one table per lineage (percentage of the row); title: shared genes and Cohen's kappa

    python plots/figure_share_seq/figure_share_seq_palantir.py --root output/share_seq --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402

FS, LAB = 8, 7
plt.rcParams.update({"font.size": FS, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
PAGE = (6.22, 2.95)                     # text width (portrait), one row
EVAL = ("evaluation/alpha0.1_K20_beta10_qlo0.01_qhi0.99/regcurve/perm10000*/alpha0.05_det0.05_pvgene_confirmnone/"
        "genesscreened_flattenfalse_axissigma_centremean_scalerms_grid50_splittrue/l2/kmedoids*/*ampw*")
LINEAGES = (("Hair_Shaft_cuticle.cortex", "Hair Shaft-cuticle.cortex", "HS"), ("Medulla", "Medulla", "Medulla"),
            ("TAC_2", "TAC-2", "IRS"))
LIN_COL = {"HS": "#E69F00", "Medulla": "#56B4E9", "IRS": "#009E73"}
TOOL_COL = {"cellrank": "#4c72b0", "palantir": "#dd8452"}
TYPES = ("E-up", "E-down", "D-up", "D-down", "P-down")
ARROW = {"up": "↑", "down": "↓"}


def one(root, pat):
    f = glob.glob(os.path.join(root, pat))
    if len(f) != 1:
        raise FileNotFoundError(f"expected one {pat}, found {f}")
    return f[0]


def load(ev, tool, code):
    sid = f"share_seq-{tool}-{code}__3d"
    g = pd.read_csv(os.path.join(ev, f"{sid}_genes.tsv"), sep="\t", index_col="gene")
    cl = pd.read_csv(os.path.join(ev, f"{sid}_clusters.tsv"), sep="\t").set_index("cluster")
    t = cl["dominant_axis"].astype(str) + "-" + cl["dominant_direction"].astype(str)
    g["type"] = g["cluster"].map(t)
    g["used_E"] = g["used_E"].astype(str).str.lower().eq("true")
    cl["type"] = t
    return g, cl


def tlabel(t):
    a, d = t.split("-")
    return a + ARROW[d]


def letter(fig, ax, s, dx=0.4):
    x0, _, _, y1 = ax.get_position().extents
    fig.text(x0 - dx / fig.get_figwidth(), y1 + 0.015, s, fontsize=FS + 3, fontweight="bold", va="bottom")


CELLTYPE_COL = {"TAC-1": "#999999", "TAC-2": "#009E73", "IRS": "#CC79A7", "Medulla": "#56B4E9",
                "Hair Shaft-cuticle.cortex": "#E69F00"}
CELLTYPE_NAME = {"Hair Shaft-cuticle.cortex": "Hair Shaft"}


def panel_pseudotime(ax, root):
    """a: pseudotime of every cell with the two tools, coloured by the annotated cell type."""
    import mudata as md
    pt = {t: pd.read_csv(os.path.join(root, f"pseudotime_{t}.csv"), header=None, index_col=0)[1]
          for t in TOOL_COL}
    cells = pt["cellrank"].index.intersection(pt["palantir"].index)
    ct = md.read_h5mu(os.path.join(root, "greta_input_cellrank.h5mu")).obs["celltype"].astype(str).reindex(cells)
    for c, col in CELLTYPE_COL.items():
        k = (ct == c).to_numpy()
        ax.scatter(pt["cellrank"][cells][k], pt["palantir"][cells][k], s=1, lw=0, alpha=0.5, color=col,
                   label=CELLTYPE_NAME.get(c, c), rasterized=True)
    tau = kendalltau(pt["cellrank"][cells], pt["palantir"][cells])[0]
    ax.plot([0, 1], [0, 1], color="0.5", lw=0.6, ls="--")
    ax.set_xlabel("CellRank pseudotime", fontsize=LAB), ax.set_ylabel("Palantir pseudotime", fontsize=LAB)
    ax.set_title(f"{len(cells):,} cells, Kendall $\\tau$ = {tau:.2f}", fontsize=LAB, pad=3)
    ax.tick_params(labelsize=LAB - 1, length=2)
    ax.legend(title="cell type", fontsize=LAB - 1.5, title_fontsize=LAB - 1.5, markerscale=5, frameon=False,
              loc="upper left", handletextpad=0.1, borderaxespad=0, labelspacing=0.2)


def panel_genes(ax, sets):
    xs = np.arange(len(LINEAGES))
    for i, (_, _, short) in enumerate(LINEAGES):
        cr, pa = set(sets["cellrank"][short][0].index), set(sets["palantir"][short][0].index)
        both, c_only, p_only = len(cr & pa), len(cr - pa), len(pa - cr)
        ax.bar(i, c_only, color=TOOL_COL["cellrank"], width=0.6)
        ax.bar(i, both, bottom=c_only, color="0.7", width=0.6)
        ax.bar(i, p_only, bottom=c_only + both, color=TOOL_COL["palantir"], width=0.6)
        ax.text(i, c_only + both + p_only + 80, f"J = {both / len(cr | pa):.2f}", ha="center", va="bottom",
                fontsize=LAB - 1)
    ax.set_xticks(xs, [s for _, _, s in LINEAGES], fontsize=LAB - 1)
    ax.set_ylabel("selected genes", fontsize=LAB), ax.tick_params(labelsize=LAB - 1, length=2)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (TOOL_COL["cellrank"], "0.7", TOOL_COL["palantir"])]
    ax.legend(h, ["CellRank only", "both", "Palantir only"], fontsize=LAB - 1.5, frameon=False, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.14), handlelength=0.8, columnspacing=0.6,
              handletextpad=0.3, borderaxespad=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)


def panel_types(axs, sets):
    out = {}
    for ax, (_, _, short) in zip(axs, LINEAGES):
        gc, gp = sets["cellrank"][short][0], sets["palantir"][short][0]
        shared = gc.index.intersection(gp.index)
        types = [t for t in TYPES if t in set(gc.loc[shared, "type"]) | set(gp.loc[shared, "type"])]
        M = pd.crosstab(gc.loc[shared, "type"], gp.loc[shared, "type"]).reindex(index=types, columns=types,
                                                                                 fill_value=0)
        n = M.to_numpy().sum()
        po = np.trace(M.to_numpy()) / n
        pe = float((M.sum(1) * M.sum(0)).sum() / n ** 2)
        kappa = (po - pe) / (1 - pe)
        out[short] = (len(shared), po, kappa)
        R = M.div(M.sum(1).replace(0, np.nan), axis=0).fillna(0).to_numpy()
        ax.imshow(R, cmap="Greys", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(R):
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=LAB - 2.5,
                    color="white" if v > 0.5 else "0.2")
        lab = [tlabel(t) for t in types]
        ax.set_xticks(range(len(types)), lab, fontsize=LAB - 2), ax.set_yticks(range(len(types)), lab,
                                                                               fontsize=LAB - 2)
        ax.tick_params(length=0, pad=1)
        ax.set_title(f"{short}: {len(shared):,} genes\n$\\kappa$ = {kappa:.2f}", fontsize=LAB - 1.5, pad=2)
        ax.set_xlabel("Palantir", fontsize=LAB - 1.5, labelpad=1)
    for k in (0, 1):
        axs[k].set_ylabel("CellRank", fontsize=LAB - 1.5)
    return out


def panel_cluster_lags(ax, sets):
    """Cluster lag of D (circle) and P (square), CellRank (x) vs Palantir (y), matched by cluster type."""
    vals = []
    for _, _, short in LINEAGES:
        cc, cp = sets["cellrank"][short][1], sets["palantir"][short][1]
        for t in TYPES:
            rc, rp = cc[cc.type == t], cp[cp.type == t]
            if len(rc) != 1 or len(rp) != 1:
                continue
            for m, mk in (("D", "o"), ("P", "s")):
                x, y = float(rc[f"median_lag_{m}"].iloc[0]), float(rp[f"median_lag_{m}"].iloc[0])
                if abs(x) > 1 or abs(y) > 1:                         # clusters with almost no E tested
                    continue
                ax.plot(x, y, mk, ms=3.5, color=LIN_COL[short], mec="white", mew=0.3)
                vals.append((x, y))
    v = np.array(vals)
    lim = 0.38
    ax.plot([-lim, lim], [-lim, lim], color="0.5", lw=0.6, ls="--")
    ax.axhline(0, color="0.9", lw=0.5), ax.axvline(0, color="0.9", lw=0.5)
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_aspect("equal")
    ax.set_xlabel("cluster lag, CellRank", fontsize=LAB), ax.set_ylabel("cluster lag, Palantir", fontsize=LAB)
    rho = spearmanr(v[:, 0], v[:, 1])[0]
    ax.set_title(f"clusters: Spearman $\\rho$ = {rho:.2f}", fontsize=LAB - 1, pad=3)
    ax.tick_params(labelsize=LAB - 1, length=2)
    h = [plt.Line2D([], [], ls="", marker=mk, color="0.4", ms=3.5) for mk in ("o", "s")]
    ax.legend(h, ["D", "P"], fontsize=LAB - 1.5, frameon=False, loc="upper left", handletextpad=0.1,
              borderaxespad=0)
    return rho


def panel_gene_lags(ax, sets):
    """Paired lag of D of the genes analysed by both tools with E tested in both."""
    txt = []
    for _, _, short in LINEAGES:
        gc, gp = sets["cellrank"][short][0], sets["palantir"][short][0]
        shared = gc.index.intersection(gp.index)
        ok = gc.loc[shared, "used_E"] & gp.loc[shared, "used_E"]
        x = gc.loc[shared[ok.to_numpy()], "lag_D"].astype(float)
        y = gp.loc[shared[ok.to_numpy()], "lag_D"].astype(float)
        keep = x.notna() & y.notna()
        ax.scatter(x[keep], y[keep], s=1, lw=0, alpha=0.35, color=LIN_COL[short], rasterized=True)
        txt.append(f"{short} {spearmanr(x[keep], y[keep])[0]:.2f}")
    ax.plot([-1, 1], [-1, 1], color="0.5", lw=0.6, ls="--")
    ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_aspect("equal")
    ax.set_xlabel("gene lag of D, CellRank", fontsize=LAB), ax.set_ylabel("gene lag of D, Palantir", fontsize=LAB)
    ax.set_title("genes: Spearman $\\rho$\n" + ", ".join(txt), fontsize=LAB - 1.5, pad=3)
    ax.tick_params(labelsize=LAB - 1, length=2)
    return txt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ev = one(a.root, EVAL)
    sets = {tool: {short: load(ev, tool, code) for code, _, short in LINEAGES} for tool in TOOL_COL}

    fig = plt.figure(figsize=PAGE)
    W, H = PAGE

    def at(top, h, left, w):
        return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H])

    ax_a = at(0.5, 1.95, 0.5, 1.6)
    panel_pseudotime(ax_a, a.root)
    ax_b = at(0.5, 1.95, 2.7, 1.0)
    panel_genes(ax_b, sets)
    ax_c = [at(0.5, 0.7, 4.25, 0.7), at(1.75, 0.7, 4.75, 0.7), at(0.5, 0.7, 5.25, 0.7)]   # HS, Medulla, IRS
    kap = panel_types(ax_c, sets)
    for ax, s, dx in ((ax_a, "a", 0.45), (ax_b, "b", 0.5), (ax_c[0], "c", 0.35)):
        letter(fig, ax, s, dx)
    print("cluster types:", {k: (n, round(po, 3), round(kp, 3)) for k, (n, po, kp) in kap.items()})
    stem = os.path.join(a.out, "figure_share_seq_palantir")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300)          # rasterised layers at >= 300 dpi
    fig.savefig(f"{stem}.png", dpi=300)
    print("saved", stem)


if __name__ == "__main__":
    main()
