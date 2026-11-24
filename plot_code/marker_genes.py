"""
Literature marker genes followed through the pipeline (validation of the SHARE-seq results).

For each gene, lineage and TI tool, from the outputs only:
    status       fitted? selected (gene-level screen)? enhancer link (3D set) or not (2D set)?
    cluster      k-medoids cluster of its set and the cluster's descriptive name
    per axis     tested, direction, half-change point u_1/2, amplitude (range of the noise-scaled
                 curve), return (transient when >= 0.5)
    lags         paired lags of D and P with respect to E (negative = chromatin first)

Writes <out>/markers_<dataset>.tsv and the figure <out>/figure_<dataset>_markers.svg/.pdf/.png:
rows = genes, columns = lineages; centred noise-scaled curves z of the tested axes (E red, P amber,
D blue; CellRank solid, Palantir dashed); panel text = CellRank cluster and the D lag of each tool.
The control set (cell-cycle markers) is summarised in markers_<dataset>_control.tsv.

    python plot_code/marker_genes.py --root <output>/share_seq --out <output>/share_seq/lineage_figures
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

import lineage_figure as lf  # noqa: E402

plt.rcParams.update({"font.size": 6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.5, "svg.fonttype": "none", "pdf.fonttype": 42})
# Ma et al. 2020 (SHARE-seq) and Li et al. 2023 (MultiVelo); Tchh is not among the fitted genes
MARKERS = {"share_seq": ("Wnt3", "Lef1", "Trps1", "Hoxc13", "Dlx3", "Cux1", "Cobll1", "Notch1", "Tubb6", "Dsc1")}
CONTROL = ("Mki67", "Top2a", "Ccnb1", "Cdk1", "Ccna2", "Birc5", "Aurkb", "Cenpf", "Pcna", "Mcm2")
TOOLS = ("cellrank", "palantir")
AX = ("E", "P", "D")
COL = {"E": "#b23a3a", "P": "#b07a12", "D": "#2b5fa6"}
LS = {"cellrank": "-", "palantir": "--"}
RUN = dict(labels="gene_labels/*/regcurve/perm10000*/*pvgene*",
           portraits="portraits/*/regcurve/perm10000*/*pvgene*/*centremean*",
           evaluation="evaluation/*/*/*/*pvgene*/*centremean*/l2/kmedoids*/*ampw*")


def stage(root, name):
    found = glob.glob(os.path.join(root, RUN[name]))
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: expected one run folder, found {found}")
    return found[0]


def gene_rows(root, dataset, tool, lin, name, genes):
    """One row per gene: status, cluster and per-axis descriptors; curves for the figure."""
    labels = ad.read_h5ad(os.path.join(stage(root, "labels"), f"{dataset}-{tool}-{lin}.h5ad"), backed="r").obs
    rows, curves = [], {}
    for g in genes:
        row = dict(gene=g, lineage=name, tool=tool)
        if g not in labels.index:
            rows.append(dict(row, status="not fitted")); continue
        if not bool(labels.at[g, "screened"]):
            rows.append(dict(row, status="not selected")); continue
        for dim in ("3d", "2d"):
            sid = f"{dataset}-{tool}-{lin}__{dim}"
            gpath = os.path.join(stage(root, "evaluation"), f"{sid}_genes.tsv")
            ev = pd.read_csv(gpath, sep="\t", index_col="gene") if os.path.exists(gpath) else pd.DataFrame()
            if g not in ev.index:
                continue
            r = ev.loc[g]
            cl = pd.read_csv(os.path.join(stage(root, "evaluation"), f"{sid}_clusters.tsv"), sep="\t") \
                .set_index("cluster")
            c = int(r["cluster"])
            row.update(status="selected, enhancer link" if dim == "3d" else "selected, no enhancer link",
                       set=dim, cluster=c, cluster_name=cl.at[c, "name"],
                       lag_D=r.get("lag_D", np.nan), lag_P=r.get("lag_P", np.nan))
            for m in AX:
                used = bool(r.get(f"used_{m}", False))
                row[f"used_{m}"] = used
                if used:
                    row.update({f"direction_{m}": r[f"direction_{m}"], f"u_half_{m}": r[f"u_half_{m}"],
                                f"amplitude_{m}": r[f"range_z_{m}"], f"return_{m}": r[f"return_{m}"]})
            a = ad.read_h5ad(os.path.join(stage(root, "portraits"), f"{sid}.h5ad"), backed="r")
            mods = list(a.uns["modalities"])
            u = np.asarray(a.uns["u_grid"], float)
            z = np.asarray(a[g].layers["z"], float).reshape(len(mods), len(u))
            curves[g] = (u, {m: z[j] for j, m in enumerate(mods) if row.get(f"used_{m}", False)})
            break
        rows.append(row)
    return rows, curves


def figure(root, dataset, out):
    genes = MARKERS[dataset]
    lins = lf.lineages(root, dataset, "cellrank")
    rows, curves = [], {}
    for tool in TOOLS:
        for lin, name in lf.lineages(root, dataset, tool):
            r, c = gene_rows(root, dataset, tool, lin, name, genes + CONTROL)
            rows += r
            curves.update({(tool, name, g): v for g, v in c.items()})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, f"markers_{dataset}.tsv"), sep="\t", index=False)
    ctrl = table[table.gene.isin(CONTROL)]
    summary = dict(runs=len(ctrl), selected=int(ctrl.status.str.startswith("selected").sum()),
                   E_tested=int((ctrl["used_E"] == True).sum()) if "used_E" in ctrl else 0,  # noqa: E712
                   E_falling=int((ctrl.get("direction_E") == -1).sum()) if "direction_E" in ctrl else 0)
    for m in AX:
        col = f"amplitude_{m}"
        summary[f"median_amplitude_{m}"] = float(ctrl[col].median()) if col in ctrl else np.nan
    summary["clusters"] = "; ".join(f"{k}: {v}" for k, v in ctrl[ctrl.tool == "cellrank"].cluster_name.value_counts()
                                    .items()) if "cluster_name" in ctrl else ""
    pd.Series(summary).to_csv(os.path.join(out, f"markers_{dataset}_control.tsv"), sep="\t", header=False)

    fig, axes = plt.subplots(len(genes), len(lins), figsize=(6.22, 1.0 * len(genes) + 0.4), sharex=True,
                             squeeze=False)
    for i, g in enumerate(genes):
        for j, (lin, name) in enumerate(lins):
            ax = axes[i, j]
            ax.axhline(0, color="0.85", lw=0.4)
            for tool in TOOLS:
                if (tool, name, g) in curves:
                    u, z = curves[(tool, name, g)]
                    for m, y in z.items():
                        ax.plot(u, y, LS[tool], color=COL[m], lw=0.9)
            sub = table[(table.gene == g) & (table.lineage == name)].set_index("tool")
            txt = []
            if "cellrank" in sub.index:
                s = sub.loc["cellrank"]
                txt.append(f"c{int(s.cluster)}" if s.status.startswith("selected") and pd.notna(s.get("cluster"))
                           else s.status)
            for tool in TOOLS:
                if tool in sub.index and pd.notna(sub.loc[tool].get("lag_D", np.nan)):
                    txt.append(f"{'CR' if tool == 'cellrank' else 'Pa'} lag D {sub.loc[tool].lag_D:+.2f}")
            ax.text(0.02, 0.97, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=5, color="0.25",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=5)
            if not any((t, name, g) in curves for t in TOOLS):              # nothing to draw: keep the label only
                ax.set_yticks([]); ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=7)
            if j == 0:
                ax.set_ylabel(g, fontsize=7, fontstyle="italic")
            if i == len(genes) - 1:
                ax.set_xlabel("$u$")
            ax.tick_params(labelsize=5)
    h = [plt.Line2D([], [], color=COL[m], lw=1) for m in AX] + \
        [plt.Line2D([], [], color="0.3", ls=LS[t], lw=1) for t in TOOLS]
    fig.legend(h, list(AX) + ["CellRank", "Palantir"], loc="lower center", ncol=5, frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=0.3, w_pad=0.6)
    stem = os.path.join(out, f"figure_{dataset}_markers")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}")
        print("saved", f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="share_seq", choices=sorted(MARKERS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    figure(a.root, a.dataset, a.out)


if __name__ == "__main__":
    main()
