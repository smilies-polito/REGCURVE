"""
Results figures of the paper (SHARE-seq, CellRank), text-block width (6.22 in), built from the panels of
figure_share_seq_ti.py and figure_share_seq_palantir.py, in the order the Results cite them; the three
figures share one float page.

    figure_share_seq_trajectory a  cell types and fate probabilities on the UMAP (root cell marked)
                                b  marker genes per cell type
                                c  pseudotime per cell type
    figure_share_seq_clusters   a  median portraits of the clusters, Hair Shaft and (smaller) Medulla, in the
                                   E-D, D-P and E-P planes
                                b  half-change point and width per cluster, Hair Shaft and Medulla; on top,
                                   share of genes with detectable expression
                                c  cluster types of the genes selected along both HS and IRS
                                d  known HS and IRS markers along the two lineages
    figure_share_seq_timing     a  cluster lags of D and P with respect to E, expression-dominant clusters
                                   of the HS and IRS lineages
                                b  fitted curves of Trps1 and Lef1 (Hair Shaft)
                                c  CellRank vs Palantir pseudotime
                                d  cluster types with the two TI tools

    python plots/figure_share_seq/figure_share_seq_results.py --root <output>/share_seq --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mudata as md  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ti, pa = module("figure_share_seq_ti"), module("figure_share_seq_palantir")
LAB = 6                                     # labels and ticks, smaller than the single-figure scripts
for m in (ti, pa):
    m.LAB = LAB
plt.rcParams.update({"font.size": 7})
W = 6.22                                    # SCITEPRESS text width (in)
MED = "Medulla"
SHORT = {"Hair Shaft-cuticle.cortex": "HS", "Hair Shaft": "HS"}


def save(fig, out, name):
    stem = os.path.join(out, name)
    for ext in ("pdf", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=300)       # rasterised layers (UMAP, scatter) at 300 dpi
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    print("saved", stem)


def panel_celltypes(ax, mdata, order):
    """UMAP coloured by cell type (colours of Figure 3d), key in two rows below the panel."""
    import numpy as np
    xy = np.asarray(mdata.obsm["X_umap"])
    ct = mdata.obs["celltype"].astype(str).to_numpy()
    o = np.random.default_rng(0).permutation(len(ct))
    ax.scatter(xy[o, 0], xy[o, 1], c=[pa.CELLTYPE_COL.get(c, "0.8") for c in ct[o]], s=1.0, lw=0, rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("UMAP 1", fontsize=LAB), ax.set_ylabel("UMAP 2", fontsize=LAB)
    ax.set_title("cell types", fontsize=LAB)
    cats = [c for c in pa.CELLTYPE_COL if c in set(ct)]
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color=pa.CELLTYPE_COL[c]) for c in cats]
    fig = ax.figure
    x0, y0 = ax.get_position().x0, ax.get_position().y0
    fig.legend(h, [SHORT.get(c, c) for c in cats], loc="upper left", ncol=3, frameon=False, fontsize=LAB - 1.5,
               bbox_to_anchor=(x0 - 0.25 / W, y0 - 0.12 / fig.get_figheight()), handletextpad=0.05,
               columnspacing=0.4, labelspacing=0.2, borderaxespad=0)


def fates_legend(fig, ax):
    """Replace the one-line legend of ti.panel_fates with a smaller one in two rows below the panel."""
    old = fig.legends.pop()
    h = getattr(old, "legend_handles", None) or old.legendHandles
    lab = [SHORT.get(t.get_text(), t.get_text()) for t in old.get_texts()]
    for x in h:
        x.set_markersize(4)
    x0, y0 = ax.get_position().x0, ax.get_position().y0
    fig.legend(h, lab, loc="upper left", ncol=(len(lab) + 1) // 2, frameon=False, fontsize=LAB - 1.5,
               bbox_to_anchor=(x0 - 0.05 / W, y0 - 0.12 / fig.get_figheight()), handletextpad=0.05,
               columnspacing=0.4, labelspacing=0.2, borderaxespad=0)


def figure_trajectory(root, tool, out):
    """Kept as small as possible: one row, legends below the UMAPs."""
    dataset = "share_seq"
    mdata = md.read_h5mu(os.path.join(root, f"greta_input_{tool}.h5mu"))
    with open(os.path.join(root, "root.json")) as fh:
        root_cell = json.load(fh)["root"]
    colours = {str(k): v for k, v in dict(mdata.uns["terminal_states"]).items()}
    ct = mdata.obs["celltype"].astype(str)
    order = list(mdata.obs.groupby(ct, observed=True)["pseudotime"].median().sort_values().index)
    scaled, panel = ti.marker_means(root, dataset, order)

    H = 1.42
    fig = plt.figure(figsize=(W, H))

    def at(top, h, left, w):
        return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H])

    t1, h1 = 0.22, 0.62
    a0, a = at(t1, h1, 0.3, 0.75), at(t1, h1, 1.12, 0.75)
    b, c = at(t1, h1, 2.75, 1.4), at(t1, h1, 5.3, 0.45)
    panel_celltypes(a0, mdata, order)
    ti.panel_fates(a, mdata, root_cell, colours, ti.LINEAGE[dataset])
    a.set_ylabel("")
    fates_legend(fig, a)
    ti.GROUP.update({"TAC / proliferation": "TAC", "hair shaft cortex": "HS", "hair shaft": "HS", "medulla": "Med."})
    ti.panel_markers(fig, b, scaled, panel, ti.CELLTYPE[dataset])
    b.tick_params(axis="x", labelsize=LAB - 1.5)                  # gene names
    for t in b.texts:                                             # group names on top
        t.set_fontsize(LAB - 1)
    ti.panel_violins(c, mdata, order, ti.CELLTYPE[dataset], colours)
    for ax, s, dx in ((a0, "a", 0.28), (b, "b", 0.7), (c, "c", 0.62)):
        ti.letter(fig, ax, s, dx)
    save(fig, out, "figure_share_seq_trajectory")


def figure_clusters(root, tool, out):
    dataset = "share_seq"
    hs, med = ti.load_set(root, dataset, tool, ti.HS), ti.load_set(root, dataset, tool, MED)
    irs = ti.load_set(root, dataset, tool, ti.IRS)
    ti.TIMING = tuple(t for t in ti.TIMING if t[0] in ("u_half", "width"))   # return and lag not shown here

    H = 3.85
    fig = plt.figure(figsize=(W, H))

    def at(top, h, left, w):
        return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H])

    # row 1: median portraits, HS (five clusters) and Medulla (two, smaller)
    t1, rg = 0.5, 0.09
    sq_h, cg_h, x_h = 0.36, 0.32, 0.42
    sq_m, cg_m = 0.28, 0.5
    grid_h = [[at(t1 + i * (sq_h + rg), sq_h, x_h + j * (sq_h + cg_h), sq_h) for j in range(len(hs["cl"]))]
              for i in range(len(ti.PLANES))]
    x_m = x_h + len(hs["cl"]) * (sq_h + cg_h) + 0.35
    off = (sq_h - sq_m) / 2
    grid_m = [[at(t1 + off + i * (sq_h + rg), sq_m, x_m + j * (sq_m + cg_m), sq_m) for j in range(len(med["cl"]))]
              for i in range(len(ti.PLANES))]
    order_h = ti.panel_medoids(fig, grid_h, hs)
    order_m = ti.panel_medoids(fig, grid_m, med)
    for grid, name in ((grid_h, "Hair Shaft lineage"), (grid_m, "Medulla lineage")):
        x0, x1 = grid[0][0].get_position().x0, grid[0][-1].get_position().x1
        fig.text((x0 + x1) / 2, 1 - (t1 - 0.33) / H, name, ha="center", va="bottom", fontsize=LAB + 0.5,
                 fontweight="bold")
    ti.letter(fig, grid_h[0][0], "a", 0.35)

    # row 2: half-change point and width per cluster (share of genes with detectable E on top)
    t2, th, tg = 2.02, 0.2, 0.07
    es_h = [at(t2 + r * (th + tg), th, x_h + 0.05, 3.3) for r in range(len(ti.TIMING))]
    es_m = [at(t2 + r * (th + tg), th, x_m, 1.2) for r in range(len(ti.TIMING))]
    ti.panel_timing(es_h, hs, order_h)
    ti.panel_timing(es_m, med, order_m)
    for ax in es_m:
        ax.set_ylabel("")
    ti.letter(fig, es_h[0], "b", 0.35)

    # row 3: cross-lineage correspondence and lineage markers
    t3, h3 = 2.95, 0.68
    c = at(t3, h3, 1.1, h3)
    ti.panel_concordance(c, hs, irs)
    d = at(t3 - 0.05, h3 + 0.25, 3.3, 1.5)
    ti.panel_lineage_markers(d, [("HS", hs), ("IRS", irs)])
    for ax, s, dx in ((c, "c", 0.45), (d, "d", 0.5)):
        ti.letter(fig, ax, s, dx)
    save(fig, out, "figure_share_seq_clusters")


def figure_timing(root, tool, out):
    dataset = "share_seq"
    hs, irs = ti.load_set(root, dataset, tool, ti.HS), ti.load_set(root, dataset, tool, ti.IRS)
    ev = pa.one(root, pa.EVAL)
    sets = {t: {short: pa.load(ev, t, code) for code, _, short in pa.LINEAGES} for t in pa.TOOL_COL}

    H = 2.55
    fig = plt.figure(figsize=(W, H))

    def at(top, h, left, w):
        return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H])

    # row 1: cluster lags (expression-dominant clusters), known regulators
    t1, h1 = 0.25, 0.68
    a = at(t1, h1, 0.75, 1.5)
    ti.panel_lags(a, [("HS", hs), ("IRS", irs)])
    fs = [at(t1, h1, 3.25 + i * 1.0, 0.85) for i in range(len(ti.KNOWN))]
    ti.panel_known(fs, hs)
    h_ax = [plt.Line2D([], [], color=ti.AXC[m], lw=1.3) for m in ti.AXES] + \
        [plt.Line2D([], [], color="0.4", lw=0.8, ls=":")]
    x_mid = (fs[0].get_position().x0 + fs[-1].get_position().x1) / 2
    fig.legend(h_ax, ["E", "P", "D", "$u_{1/2}$"], loc="upper center", ncol=4,
               bbox_to_anchor=(x_mid, 1 - (t1 + h1 + 0.24) / H), frameon=False, fontsize=LAB,
               handlelength=1.2, columnspacing=0.8, borderaxespad=0)
    for ax, s, dx in ((a, "a", 0.7), (fs[0], "b", 0.4)):
        ti.letter(fig, ax, s, dx)

    # row 2: robustness to the TI tool (Palantir): pseudotime and cluster types
    t2, h2 = 1.5, 0.78
    c = at(t2, h2, 0.42, 0.95)
    pa.CELLTYPE_NAME["Hair Shaft-cuticle.cortex"] = "HS"
    pa.panel_pseudotime(c, root)
    c.title.set_fontsize(LAB - 1)
    hd, ld = c.get_legend_handles_labels()                       # cell-type key outside the scatter, right of c
    c.get_legend().remove()
    c.legend(hd, ld, fontsize=LAB - 1.5, markerscale=3, frameon=False, loc="upper left",
             bbox_to_anchor=(1.02, 1), handletextpad=0.05, borderaxespad=0, labelspacing=0.2, handlelength=0.8)
    d = [at(t2 + 0.02, 0.6, 2.9 + i * 1.0, 0.6) for i in range(len(pa.LINEAGES))]
    kap = pa.panel_types(d, sets)
    for ax in d[1:]:
        ax.set_ylabel("")
    print("cluster types:", {k: (n, round(po, 3), round(kp, 3)) for k, (n, po, kp) in kap.items()})
    for ax, s, dx in ((c, "c", 0.4), (d[0], "d", 0.4)):
        ti.letter(fig, ax, s, dx)
    save(fig, out, "figure_share_seq_timing")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="<output>/share_seq")
    ap.add_argument("--tool", default="cellrank")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    figure_trajectory(a.root, a.tool, a.out)
    figure_clusters(a.root, a.tool, a.out)
    figure_timing(a.root, a.tool, a.out)


if __name__ == "__main__":
    main()
