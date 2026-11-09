from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # greta/

import anndata as ad
import numpy as np
import pandas as pd

import utils
from lineage import OUTPUT, TOOLS

MODALITIES = ("E", "P", "D")


def lineage_code(output, dataset, tool, lineage):
    names = []
    for f in sorted(glob.glob(os.path.join(output, dataset, "lineage_domain",
                                           f"{dataset}-{tool}-*.h5ad"))):
        e = ad.read_h5ad(f, backed="r").uns["lineage_domain"]
        names.append(str(e["lineage"]))
        if str(e["lineage"]) == lineage:
            return str(e["code"])
    raise KeyError(f"lineage {lineage!r} not found for {dataset}/{tool}; available: {names}")


def load_curves(output, dataset, code):
    """curves on pyGAM's grid: (G, P, 3) each, plus the grid and the fit files."""
    g = ad.read_h5ad(os.path.join(output, dataset, "lineage_fit", f"{code}.h5ad"))
    q = ad.read_h5ad(os.path.join(output, dataset, "lineage_fit_pygam", f"{code}.h5ad"))
    if not g.obs_names.equals(q.obs_names):
        raise ValueError("the two fit files have different genes or gene order")
    u = np.asarray(q.uns["lineage_fit"]["u_grid"], dtype=np.float64)
    meta = g.uns["lineage_fit"]
    K = int(meta["K"])
    Bg = utils.bspline_basis(u, np.asarray(meta["knots"], dtype=np.float64), 3).toarray()
    coef = np.asarray(g.X, dtype=np.float64).reshape(g.n_obs, len(MODALITIES), K)
    greta = np.einsum("pk,gmk->gpm", Bg, coef)
    pygam = np.stack([np.asarray(q.obsm[f"curve_{m}"], dtype=np.float64) for m in MODALITIES], 2)
    return u, greta, pygam, g, q


def compare(a, b, sd):
    """Row-wise agreement of curves a, b (n, P)."""
    d = a - b
    rmse = np.sqrt((d ** 2).mean(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        corr = (ac * bc).sum(1) / np.sqrt((ac ** 2).sum(1) * (bc ** 2).sum(1))
        rmse_sd = rmse / sd
    return dict(rmse_sd=rmse_sd, curve_corr=corr, rmse=rmse,
                amplitude_greta=np.ptp(a, 1), amplitude_pygam=np.ptp(b, 1))


def plot(path, u, greta, pygam, picks, genes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 3
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.8 * nrow), squeeze=False,
                             constrained_layout=True)
    for ax, (i, j, tag, val) in zip(axes.ravel(), picks):
        ax.plot(u, greta[i, :, j], color="#2a78d6", lw=2, label="REGCURVE")
        ax.plot(u, pygam[i, :, j], color="#eb6834", lw=2, ls="--", label="pyGAM")
        ax.set_title(f"{genes[i]} · {MODALITIES[j]} · {tag} (diff/sd = {val:.3f})",
                     fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(dataset, tool, lineage, output=OUTPUT, n_genes=500, n_plot=9, seed=0):
    code = lineage_code(output, dataset, tool, lineage)
    u, greta, pygam, g, q = load_curves(output, dataset, code)
    genes = np.asarray(g.obs_names.astype(str))
    N = float(g.uns["lineage_fit"]["N"])                 
    rng = np.random.default_rng(seed)

    rows = []
    for j, m in enumerate(MODALITIES):
        fitted = np.flatnonzero(np.isfinite(q.obs[f"lam_{m}"].to_numpy(float)))   
        if fitted.size == 0:
            continue
        idx = np.sort(rng.choice(fitted, size=min(n_genes, fitted.size), replace=False)) \
            if n_genes else fitted
        sd = np.sqrt(np.maximum(g.obs[f"rss0_{m}"].to_numpy(float)[idx], 0) / N)
        rows.append(pd.DataFrame(dict(gene=genes[idx], gene_idx=idx, modality=m,
                                      **compare(greta[idx, :, j], pygam[idx, :, j], sd))))
    if not rows:
        raise ValueError("pyGAM fitted no axis in this lineage")
    t = pd.concat(rows, ignore_index=True)

    summary = pd.DataFrame([dict(
        modality=m, n_axes=len(s), rmse_sd_median=s.rmse_sd.median(),
        rmse_sd_q90=s.rmse_sd.quantile(0.9), frac_rmse_sd_lt_0_1=float((s.rmse_sd < 0.1).mean()),
        curve_corr_median=s.curve_corr.median())
        for m, s in [*t.groupby("modality", sort=False), ("all", t)]])

    out_dir = os.path.join(output, dataset, "compare_pygam", code)
    os.makedirs(out_dir, exist_ok=True)
    t.drop(columns="gene_idx").to_csv(os.path.join(out_dir, "curves.tsv"), sep="\t", index=False)
    summary.to_csv(os.path.join(out_dir, "summary.tsv"), sep="\t", index=False)

    picks = []                                           
    for j, m in enumerate(MODALITIES):
        s = t[(t.modality == m) & t.rmse_sd.notna()].sort_values("rmse_sd", ascending=False)
        if s.empty:
            continue
        pos = np.unique(np.linspace(0, len(s) - 1, max(1, n_plot // 3)).round().astype(int))
        for p in pos:
            tag = "worst" if p == 0 else ("best" if p == len(s) - 1 else "middle")
            picks.append((int(s.gene_idx.iloc[p]), j, tag, float(s.rmse_sd.iloc[p])))
    plot(os.path.join(out_dir, "curves.png"), u, greta, pygam, picks, genes)

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[compare] wrote {out_dir}")
    return summary



if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--tool", required=True, choices=TOOLS)
    p.add_argument("--lineage", required=True, help="lineage name as stored by S2")
    p.add_argument("--output", default=OUTPUT)
    p.add_argument("--n-genes", type=int, default=500, help="axes sampled per modality (0 = all)")
    p.add_argument("--n-plot", type=int, default=9, help="example axes in curves.png")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.lineage, a.output, a.n_genes, a.n_plot, a.seed)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e}")
