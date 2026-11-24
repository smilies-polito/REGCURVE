"""Figures for one distances run folder.

Reads the folder written by greta/distances.py
(<output>/<dataset>/distances/<domain>/<fit>/<labels>/<portraits>/<distance>/) and saves in it:

    distances_A_pairwise.<fmt>    distribution of all pairwise distances, one panel per set
    distances_B_neighbours.<fmt>  distribution of each gene's distance to its k-th nearest neighbour
    distances_C_matrices.<fmt>    distance matrices ordered by cluster (from the matching clusters folder)

For L2 on centred, unit-RMS portraits d = sqrt(2 (1 - r)), r the correlation of the stacked curves,
so the panels mark d = sqrt(2) (uncorrelated) and show r on a top axis.

    python plot_code/distances.py <distance run folder> [--k 10] [--format png|pdf|svg] [--dpi 300]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAX_PAIRS = 2_000_000
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(folder: str) -> tuple[pd.DataFrame, dict, str]:
    """Summary table, {set: (D, genes)} and the distance name."""
    table = pd.read_csv(os.path.join(folder, "distances.tsv"), sep="\t")
    with open(os.path.join(folder, "config.json")) as fh:
        name = json.load(fh).get("run", os.path.basename(folder))
    mats = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        z = np.load(f)
        mats[os.path.basename(f)[:-4]] = (z["D"].astype(np.float64), z["genes"])
    if not mats:
        raise FileNotFoundError(f"no <set>.npz in {folder}")
    table = table[table["set"].isin(mats)].copy()
    table["lineage"] = [s.split("-", 2)[2].rsplit("__", 1)[0] for s in table["set"]]
    table = table.sort_values(["dim", "lineage", "tool"], ascending=[False, True, True]).reset_index(drop=True)
    return table, mats, name


def short(row) -> str:
    return f"{row.lineage} ({row.tool}) {row.dim.upper()}"


def pair_sample(D: np.ndarray, rng) -> np.ndarray:
    iu = np.triu_indices(len(D), k=1)
    d = D[iu]
    return rng.choice(d, MAX_PAIRS, replace=False) if d.size > MAX_PAIRS else d


def kth_neighbour(D: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(D) - 1)
    if k < 1:
        return np.array([])
    M = D.copy()
    np.fill_diagonal(M, np.inf)
    return np.partition(M, k - 1, axis=1)[:, k - 1]


def grid(n: int):
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow + 0.6), sharex=True, squeeze=False)
    flat = list(axs.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def corr_axis(ax, l2: bool) -> None:
    if not l2:
        return
    top = ax.secondary_xaxis("top", functions=(lambda d: 1 - np.asarray(d) ** 2 / 2,
                                               lambda r: np.sqrt(np.clip(2 * (1 - np.asarray(r)), 0, None))))
    top.set_xticks([1, 0.5, 0, -0.5, -1])
    top.tick_params(labelsize=7)


def plot_pairwise(table, mats, name, title):
    l2 = name == "l2"
    rng = np.random.default_rng(0)
    fig, axs = grid(len(table))
    xmax = max(float(np.nanmax(m[0])) for m in mats.values())
    bins = np.linspace(0, xmax, 60)
    for ax, row in zip(axs, table.itertuples()):
        d = pair_sample(mats[row.set][0], rng)
        ax.hist(d, bins=bins, density=True, color="#c0504d" if row.dim == "3d" else "#e8a39f")
        ax.axvline(np.median(d), color="k", lw=0.9)
        if l2:
            ax.axvline(np.sqrt(2), color="0.4", lw=0.8, ls=":")
        ax.set_title(f"{short(row)}\nn = {row.n_genes:,}, median = {np.median(d):.2f}", fontsize=8)
        corr_axis(ax, l2)
    for ax in list(axs)[-4:]:
        ax.set_xlabel(f"{name} distance")
    note = " (dotted: sqrt(2) = uncorrelated; top axis: correlation r)" if l2 else ""
    fig.suptitle(f"{title}: pairwise {name} distances, solid line = median{note}", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_neighbours(table, mats, name, title, k):
    l2 = name == "l2"
    fig, axs = grid(len(table))
    xmax = max(float(np.nanmax(m[0])) for m in mats.values())
    bins = np.linspace(0, xmax, 60)
    for ax, row in zip(axs, table.itertuples()):
        D = mats[row.set][0]
        nn = kth_neighbour(D, k)
        pairs = pair_sample(D, np.random.default_rng(0))
        ax.hist(pairs, bins=bins, density=True, histtype="step", color="0.5", label="all pairs")
        ax.hist(nn, bins=bins, density=True, alpha=0.75, color="#4472c4", label=f"{k}th neighbour")
        ax.axvline(np.median(nn), color="#1f3d7a", lw=0.9)
        ax.set_title(f"{short(row)}\nmedian {k}-NN = {np.median(nn):.2f}", fontsize=8)
        corr_axis(ax, l2)
    list(axs)[0].legend(frameon=False, fontsize=7)
    for ax in list(axs)[-4:]:
        ax.set_xlabel(f"{name} distance")
    fig.suptitle(f"{title}: distance of each gene to its {k}th nearest neighbour vs all pairs "
                 f"(well separated neighbourhoods sit far left of the grey curve)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def find_clusters(folder: str) -> str | None:
    """The clustering run folder matching this distance folder (only one is expected)."""
    found = sorted(d for d in glob.glob(os.path.join(folder.replace(f"{os.sep}distances{os.sep}",
                                                                     f"{os.sep}clusters{os.sep}"), "*"))
                   if os.path.isdir(d) and glob.glob(os.path.join(d, "*.h5ad")))
    return found[0] if found else None


def display_order(D: np.ndarray, labels: np.ndarray, max_genes: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Gene indices to show: a cluster-stratified subsample, ordered by cluster and, within each
    cluster, by the leaves of an average-linkage tree."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    n = len(D)
    keep = np.arange(n) if n <= max_genes else np.sort(np.concatenate([
        rng.choice(idx, max(2, int(round(max_genes * idx.size / n))), replace=False) if idx.size > 2 else idx
        for idx in (np.flatnonzero(labels == c) for c in np.unique(labels))]))
    order = []
    for c in sorted(np.unique(labels[keep]), key=lambda c: -np.sum(labels == c)):
        idx = keep[labels[keep] == c]
        if idx.size > 2:
            sub = D[np.ix_(idx, idx)]
            idx = idx[leaves_list(linkage(squareform(sub, checks=False), "average"))]
        order.extend(idx)
    order = np.asarray(order)
    return order, labels[order]


def plot_matrices(table, mats, name, title, clusters_dir, max_genes):
    rng = np.random.default_rng(0)
    n = len(table)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(3.3 * ncol, 3.5 * nrow + 0.5))
    vmax = 2.0 if name == "l2" else max(float(np.nanmax(m[0])) for m in mats.values())
    cmap = plt.get_cmap("tab10")
    im = None
    for i, row in enumerate(table.itertuples()):
        D, genes = mats[row.set]
        labels = np.zeros(len(D), dtype=int)
        k_text = "no clusters found"
        if clusters_dir and os.path.exists(os.path.join(clusters_dir, f"{row.set}.h5ad")):
            import anndata as ad
            obs = ad.read_h5ad(os.path.join(clusters_dir, f"{row.set}.h5ad")).obs
            labels = obs["cluster"].reindex(pd.Index(genes).astype(str)).fillna(0).to_numpy(int)
            k_text = f"k = {len(np.unique(labels))}"
        order, lab = display_order(D, labels, max_genes, rng)
        r, c = divmod(i, ncol)
        ax = fig.add_axes([c / ncol + 0.035 / ncol * 3, 1 - (r + 1) / nrow + 0.05 / nrow,
                           0.72 / ncol, 0.78 / nrow])
        bar = fig.add_axes([c / ncol + 0.035 / ncol * 3 - 0.03 / ncol, 1 - (r + 1) / nrow + 0.05 / nrow,
                            0.025 / ncol, 0.78 / nrow])
        im = ax.imshow(D[np.ix_(order, order)], cmap="magma_r", vmin=0, vmax=vmax, interpolation="nearest",
                       aspect="auto")
        bar.imshow((lab - 1)[:, None] % 10, cmap=cmap, vmin=0, vmax=9, aspect="auto", interpolation="nearest")
        for b in np.flatnonzero(np.diff(lab)) + 0.5:
            ax.axhline(b, color="white", lw=0.6)
            ax.axvline(b, color="white", lw=0.6)
        shown = f"{len(order):,} of {len(D):,} genes" if len(order) < len(D) else f"{len(D):,} genes"
        ax.set_title(f"{short(row)}\n{k_text}, {shown}", fontsize=8)
        for a in (ax, bar):
            a.set_xticks([])
            a.set_yticks([])
    cax = fig.add_axes([0.25, -0.02, 0.5, 0.012])
    fig.colorbar(im, cax=cax, orientation="horizontal", label=f"{name} distance"
                 + (" (0 identical, 1.41 uncorrelated, 2 opposite)" if name == "l2" else ""))
    fig.suptitle(f"{title}: {name} distance matrices, genes ordered by cluster (side bar) and by "
                 f"average linkage within cluster", x=0.01, ha="left", y=1.02, fontsize=9)
    return fig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="distances run folder (contains distances.tsv and <set>.npz)")
    ap.add_argument("--k", type=int, default=10, help="neighbour rank for panel B")
    ap.add_argument("--clusters", default=None,
                    help="clustering run folder for panel C (default: the one matching this distance folder)")
    ap.add_argument("--max-genes", type=int, default=1500, help="genes shown per matrix in panel C")
    ap.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    folder = os.path.abspath(args.folder)
    table, mats, name = load(folder)
    title = str(table["dataset"].iloc[0])
    clusters_dir = os.path.abspath(args.clusters) if args.clusters else find_clusters(folder)
    print("clusters:", clusters_dir)
    figs = {"A_pairwise": plot_pairwise(table, mats, name, title),
            "B_neighbours": plot_neighbours(table, mats, name, title, args.k),
            "C_matrices": plot_matrices(table, mats, name, title, clusters_dir, args.max_genes)}
    for key, fig in figs.items():
        path = os.path.join(folder, f"distances_{key}.{args.format}")
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
