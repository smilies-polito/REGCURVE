"""Figures for one gene_labels run folder.

Reads the folder written by greta/gene_labels.py
(<output>/<dataset>/gene_labels/<domain run>/<fit run>/<label run>/) and saves four images in it:

    gene_labels_A_selection.<fmt>   genes with an enhancer link per tool x lineage: untested, not selected, selected
    gene_labels_B_patterns.<fmt>    tested-axis patterns among screened genes
    gene_labels_C_detection.<fmt>   fraction of genes screened against each axis's detection rate
    gene_labels_D_pvalues.<fmt>     permutation p-values of tested axes, with per-axis BH counts

    python plot_code/gene_labels.py <label run folder> [--format png|pdf|svg] [--dpi 300]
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
from matplotlib.lines import Line2D  # noqa: E402

AXES = ("E", "P", "D")
TESTED = ("tested", "flat", "dynamic")
ALPHA = 0.05
MIN_DETECT = 0.05
MIN_BIN_GENES = 20
TOOL_STYLE = {"cellrank": "-", "palantir": "--"}
SEGMENTS = [("untested", "#c9c9c9", "Untested (no axis detected in at least 5% of cells)"),
            ("not_screened", "#8fb3d9", "Tested, not selected"),
            ("screened", "#c0504d", "Tested, selected (portrait)")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


# ======================================================================= data
def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def load(folder: str) -> tuple[pd.DataFrame, dict]:
    """Summary table and {code: per-gene label table} of one label run folder."""
    summary = pd.read_csv(os.path.join(folder, "gene_labels.tsv"), sep="\t")
    tables = {}
    for code in summary["code"]:
        path = os.path.join(folder, f"{code}.h5ad")
        if os.path.exists(path):
            tables[code] = ad.read_h5ad(path).obs
    if not tables:
        raise FileNotFoundError(f"no label tables (<code>.h5ad) in {folder}")
    summary = summary[summary["code"].isin(tables)].sort_values(["lineage", "tool"]).reset_index(drop=True)
    return summary, tables


def label(row) -> str:
    return f"{row.lineage} ({row.tool})"


def lineage_colours(summary: pd.DataFrame) -> dict:
    lineages = sorted(summary["lineage"].unique())
    cmap = plt.get_cmap("tab10")
    return {lin: cmap(i % 10) for i, lin in enumerate(lineages)}


def series_legend(summary: pd.DataFrame, colours: dict) -> list:
    handles = [Line2D([], [], color=colours[l], lw=2, label=l) for l in sorted(colours)]
    handles += [Line2D([], [], color="0.3", ls=TOOL_STYLE.get(t, ":"), label=t)
                for t in sorted(summary["tool"].unique())]
    return handles


def is_tested(t: pd.DataFrame, m: str) -> np.ndarray:
    return t[f"state_{m}"].astype(str).isin(TESTED).to_numpy() & np.isfinite(t[f"p_{m}"].to_numpy(float))


# ===================================================================== panels
def plot_selection(summary: pd.DataFrame, tables: dict, title: str):
    """A: one stacked bar per tool x lineage over the genes with an enhancer link (the genes that can
    receive an E, P, D portrait): untested, tested but not selected, and selected. Untested genes are
    labelled with their share of all linked genes, the other two with their share of tested genes."""
    counts = []
    for row in summary.itertuples():
        t = tables[row.code]
        link = t["has_enhancer_link"].to_numpy(bool)
        cat = t["category"].astype(str).to_numpy()[link]
        scr = t["screened"].to_numpy(bool)[link]
        counts.append(dict(untested=int((cat == "untested").sum()), not_screened=int((cat == "not_screened").sum()),
                           screened=int(scr.sum()), linked=int(link.sum()), total=len(t)))
    counts = pd.DataFrame(counts)
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(summary) + 1.6))
    y = np.arange(len(summary))[::-1]
    left = np.zeros(len(summary))
    tested = (counts["not_screened"] + counts["screened"]).to_numpy()
    for key, colour, name in SEGMENTS:
        v = counts[key].to_numpy()
        ax.barh(y, v, left=left, color=colour, label=name, edgecolor="white", lw=0.5, height=0.7)
        for yi, li, vi, li_tot, ti in zip(y, left, v, counts["linked"], tested):
            if key == "untested":
                ax.text(li - 80, yi, f"{vi:,}\n({vi / li_tot:.1%})", ha="right", va="center", fontsize=6.5, color="0.35")
            else:
                ax.text(li + vi / 2, yi, f"{vi:,}\n({vi / ti:.1%} of tested)", ha="center", va="center", fontsize=7,
                        color="white" if key == "screened" else "black")
        left += v
    ax.set_yticks(y, [label(r) for r in summary.itertuples()])
    ax.set_xlim(-0.12 * counts["linked"].max(), counts["linked"].max() * 1.01)
    ax.set_xlabel(f"Genes with an enhancer link ({counts['linked'].iloc[0]:,} of {counts['total'].iloc[0]:,} fitted genes)")
    ax.set_title(f"{title}: gene selection (Simes + BH, q < {ALPHA}); untested shown as a share of linked genes",
                 loc="left", fontsize=9)
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13 - 0.5 / len(summary)), fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_patterns(summary: pd.DataFrame, tables: dict, title: str):
    """B: share of screened genes per tested-axis pattern, with an UpSet-style axis matrix."""
    shares = {}
    for row in summary.itertuples():
        t = tables[row.code]
        pat = t.loc[t["screened"].to_numpy(bool), "pattern"].astype(str)
        shares[label(row)] = pat.value_counts(normalize=True)
    shares = pd.DataFrame(shares).fillna(0.0)
    shares = shares.loc[shares.median(axis=1).sort_values(ascending=False).index]
    patterns = list(shares.index)
    x = np.arange(len(patterns))
    colours = lineage_colours(summary)

    fig, (ax, mx) = plt.subplots(2, 1, figsize=(max(5.5, 0.75 * len(patterns) + 2.5), 4.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.1], hspace=0.05))
    ax.bar(x, shares.median(axis=1), color="0.8", width=0.7, label="Median")
    rng = np.random.default_rng(0)
    for row in summary.itertuples():
        jitter = rng.uniform(-0.2, 0.2, len(patterns))
        ax.scatter(x + jitter, shares[label(row)], s=14, color=colours[row.lineage],
                   marker="o" if row.tool == "cellrank" else "^", edgecolor="white", lw=0.4, zorder=3)
    ax.set_ylabel("Share of screened genes")
    ax.set_title(f"{title}: tested axes of screened genes", loc="left")
    handles = [Line2D([], [], color=colours[l], marker="o", ls="", label=l) for l in sorted(colours)]
    handles += [Line2D([], [], color="0.3", marker=m, ls="", label=t)
                for t, m in (("cellrank", "o"), ("palantir", "^")) if t in set(summary["tool"])]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper right")

    for i, p in enumerate(patterns):
        states = dict(zip(p[0::2], p[1::2]))
        for j, m in enumerate(AXES):
            s = states.get(m, ".")
            yj = len(AXES) - 1 - j
            if s == "x":
                mx.scatter(i, yj, marker="x", s=30, color="0.55")
            else:
                mx.scatter(i, yj, s=55, color="0.15" if s != "." else "white", edgecolor="0.15", lw=0.8)
    mx.set_yticks(range(len(AXES)), AXES[::-1])
    mx.set_ylim(-0.6, len(AXES) - 0.4)
    mx.set_xticks(x, patterns, rotation=45, ha="right", fontsize=7)
    mx.spines[["left", "bottom"]].set_visible(False)
    mx.tick_params(left=False)
    mx.text(1.01, 0.5, "filled: tested\nopen: untested\nx: no enhancer link", transform=mx.transAxes,
            fontsize=7, va="center")
    fig.subplots_adjust(left=0.12, right=0.8, bottom=0.2, top=0.92)
    return fig


def plot_detection(summary: pd.DataFrame, tables: dict, title: str):
    """C: fraction of genes screened per detection bin of each axis (axes with D n/a dropped)."""
    edges = np.logspace(-3, 0, 16)
    centres = np.sqrt(edges[:-1] * edges[1:])
    colours = lineage_colours(summary)
    fig, axs = plt.subplots(1, len(AXES), figsize=(10, 3.4), sharey=True)
    for ax, m in zip(axs, AXES):
        for row in summary.itertuples():
            t = tables[row.code]
            keep = t[f"state_{m}"].astype(str).to_numpy() != "n/a"
            det = np.clip(t[f"detect_{m}"].to_numpy(float)[keep], edges[0], edges[-1])
            scr = t["screened"].to_numpy(bool)[keep]
            idx = np.clip(np.digitize(det, edges) - 1, 0, len(centres) - 1)
            n = np.bincount(idx, minlength=len(centres))
            k = np.bincount(idx, weights=scr, minlength=len(centres))
            ok = n >= MIN_BIN_GENES
            ax.plot(centres[ok], k[ok] / n[ok], color=colours[row.lineage], ls=TOOL_STYLE.get(row.tool, ":"),
                    marker=".", ms=4, lw=1.2)
        ax.axvline(MIN_DETECT, color="0.4", lw=0.8, ls=":")
        ax.text(MIN_DETECT * 1.08, 1.0, f"{MIN_DETECT:.0%}", fontsize=7, color="0.4", va="top")
        ax.set_xscale("log")
        ax.set_xlim(edges[0], edges[-1])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"Detection rate of {m}")
        ax.set_title(m, loc="left")
    axs[0].set_ylabel("Fraction of genes screened")
    axs[0].set_ylim(0, 1.02)
    axs[-1].legend(handles=series_legend(summary, colours), frameon=False, fontsize=7,
                   loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"{title}: selection against detection (detection = share of lineage cells; bins with >= {MIN_BIN_GENES} genes; "
                 f"D without enhancer link excluded)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_pvalues(summary: pd.DataFrame, tables: dict, title: str):
    """D: histograms of tested-axis p-values, with per-axis BH dynamic counts and floor hits."""
    bins = np.linspace(0, 1, 41)
    colours = lineage_colours(summary)
    fig, axs = plt.subplots(1, len(AXES), figsize=(10, 3.4), sharey=True)
    for ax, m in zip(axs, AXES):
        n_dyn, n_test, n_floor = [], [], []
        for row in summary.itertuples():
            t = tables[row.code]
            tested = is_tested(t, m)
            p = t[f"p_{m}"].to_numpy(float)[tested]
            floor = t[f"p_floor_{m}"].to_numpy(float)[tested]
            n_test.append(p.size)
            n_dyn.append(int((bh(p) < ALPHA).sum()))
            n_floor.append(int((p <= floor * (1 + 1e-9)).sum()))
            h, _ = np.histogram(p, bins=bins, density=True)
            ax.stairs(h, bins, color=colours[row.lineage], ls=TOOL_STYLE.get(row.tool, ":"), lw=1.1)
        ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
        share = np.array(n_dyn) / np.maximum(n_test, 1)
        ax.text(0.97, 0.95, f"dynamic (BH q < {ALPHA}): {min(n_dyn):,}-{max(n_dyn):,}\n"
                            f"= {share.min():.0%}-{share.max():.0%} of tested\n"
                            f"at p floor: {min(n_floor):,}-{max(n_floor):,}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xlabel(f"Permutation p-value of {m}")
        ax.set_title(m, loc="left")
    axs[0].set_ylabel("Density (uniform = 1)")
    axs[-1].legend(handles=series_legend(summary, colours), frameon=False, fontsize=7,
                   loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"{title}: p-values of tested axes (ranges over tool x lineage)", x=0.01, ha="left",
                 fontsize=9)
    fig.tight_layout()
    return fig


PANELS = {"A_selection": plot_selection, "B_patterns": plot_patterns,
          "C_detection": plot_detection, "D_pvalues": plot_pvalues}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="gene_labels run folder (contains gene_labels.tsv and <code>.h5ad)")
    ap.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    folder = os.path.abspath(args.folder)
    summary, tables = load(folder)
    title = str(summary["dataset"].iloc[0])
    for name, fn in PANELS.items():
        fig = fn(summary, tables, title)
        path = os.path.join(folder, f"gene_labels_{name}.{args.format}")
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
