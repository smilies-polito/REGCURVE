"""
Contribution of chromatin (chromatin/structural.py) for one dataset, from its outputs only
(one figure at the width of the text block):

    a  homogeneity of the joint partition with respect to the expression partition
    b  silhouette of the joint partition

One group per lineage and joint representation (E+P, E+D, E+P+D). For each TI tool, the grey bar is
the 2.5-97.5% range of the own-vs-swapped chromatin null (tick = null mean) and the dot the observed
value with the gene's own chromatin. Completeness is not drawn: with the k selected here it follows
homogeneity closely (both are in structure_<tool>.tsv).

Saves <out>/figure_<dataset>_chromatin.svg / .pdf / .png.

    python plot_code/chromatin_figure.py --root <output>/share_seq --out <output>/share_seq/lineage_figures
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
PAGE = (6.22, 3.4)
TOOL = {"cellrank": ("CellRank", "#4c72b0"), "palantir": ("Palantir", "#dd8452")}
DATASETS = ("share_seq", "10x_genomics")
NICE = {"share_seq": {"Hair_Shaft_cuticle.cortex": "Hair Shaft", "TAC_2": "TAC-2 (IRS)"}}
DOMAIN = "lineage_domain/alpha0.1_K20_beta10_qlo0.01_qhi0.99/domain.tsv"
REPS = ("E+P", "E+D", "E+P+D")
STATS = (("homogeneity", "homogeneity w.r.t. expression"), ("silhouette", "silhouette"))
RUN = "chromatin_structure/*/*/*/*pvgene*/*centremean*/l2/kmedoids*/eused_kselect_perm*"


def load(root: str) -> pd.DataFrame:
    found = glob.glob(os.path.join(root, RUN))
    if len(found) != 1:
        raise FileNotFoundError(f"chromatin_structure: expected one run folder, found {found}")
    return pd.concat([pd.read_csv(os.path.join(found[0], f"structure_{t}.tsv"), sep="\t") for t in TOOL],
                     ignore_index=True)


def panel(ax, table, names, dataset, stat, label, letter):
    x, ticks, ticklabels = 0.0, [], []
    lins = sorted({(c.split("-", 2)[2], NICE.get(dataset, {}).get(c.split("-", 2)[2], names[c])) for c in table.code},
                  key=lambda x: x[1])
    for li, (code, nice) in enumerate(lins):
        if li:
            ax.axvline(x - 0.88, color="0.85", lw=0.5)
        start = x
        for rep in REPS:
            for k, (tool, (tname, col)) in enumerate(TOOL.items()):
                r = table[(table.tool == tool) & (table.code == f"{dataset}-{tool}-{code}")
                          & (table.representation == rep)]
                if r.empty:                                          # lineage not found by this tool
                    continue
                r = r.iloc[0]
                xx = x + (k - 0.5) * 0.36
                ax.plot([xx, xx], [r[f"null_q025_{stat}"], r[f"null_q975_{stat}"]], color="0.72", lw=3.2,
                        solid_capstyle="butt", zorder=1)
                ax.plot([xx - 0.12, xx + 0.12], [r[f"null_mean_{stat}"]] * 2, color="0.35", lw=0.8, zorder=2)
                ax.scatter(xx, r[stat], s=16, color=col, edgecolor="white", linewidth=0.6, zorder=3,
                           label=tname if tname not in ax.get_legend_handles_labels()[1] else None)
            ticks.append(x); ticklabels.append(rep)
            x += 1.35
        ax.text((start + x - 1.35) / 2, 1.02, nice, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=6.5)
        x += 0.4
    ax.set_xticks(ticks, ticklabels, fontsize=5.5)
    ax.set_xlim(-0.6, x - 0.95)
    ax.set_ylabel(label)
    ax.grid(axis="y", color="0.93", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(-0.07, 1.1, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def figure(root: str, dataset: str, out: str):
    table = load(root)
    dom = pd.read_csv(os.path.join(root, DOMAIN), sep="\t")
    names = dict(zip(dom.code, dom.lineage))                         # lineage names of the membership table
    fig, axes = plt.subplots(1, 2, figsize=PAGE, gridspec_kw=dict(wspace=0.28))
    for ax, (stat, label), letter in zip(axes, STATS, "ab"):
        panel(ax, table, names, dataset, stat, label, letter)
    null = plt.Line2D([], [], color="0.72", lw=3.2, label="swapped chromatin, 95% range")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h + [null], [f"{x}, own chromatin" for x in lab] + [null.get_label()], loc="lower center",
               ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.15)
    stem = os.path.join(out, f"figure_{dataset}_chromatin")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300)
        print("saved", f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="share_seq", choices=DATASETS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    figure(a.root, a.dataset, a.out)


if __name__ == "__main__":
    main()
