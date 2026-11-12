"""Curve agreement between lineage fit runs (any engine: regcurve, mgcv, pygam).

    python test/compare_pygam.py --dataset share_seq --tool cellrank \
        --runs regcurve/perm20_nlam60_... mgcv/perm20_... pygam/spl20_...

A run is `<engine>/<fit run>` inside --domain-run (default: the only domain run), or
`<domain run>/<engine>/<fit run>` to compare across domain runs (e.g. two values of K).
Every lineage present in all runs is compared (or only --lineage). A file is read as
pyGAM-style when it stores curves in obsm["curve_<m>"], otherwise as B-spline coefficients
(uns["lineage_fit"]["knots"]).

For each pair of runs and each modality: rmse/sd, curve correlation and amplitudes on a common
u grid (the first pyGAM-style file's u_grid, else 100 points on [0.01, 0.99]), on the same sample
of axes (genes with a curve in every run). The edf of each fit is reported next to the curves.

Outputs go to <output>/<dataset>/compare_pygam/<domain run>/<runA:runB:...>/<sample>/<code>/ when
all runs share a domain run, else to compare_pygam/<runA:runB:...>/<sample>/<code>/ with full run
paths; `/` inside a run becomes `+`, and <sample> is genes<n>_seed<s> (or genes-all for
--n-genes 0). config.json there lists the runs compared.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # greta/

import anndata as ad
import numpy as np
import pandas as pd

import utils
from lineage import OUTPUT, TOOLS, resolve_domain_run, write_config

MODALITIES = ("E", "P", "D")
# categorical slots in fixed order (blue, orange, aqua, yellow, magenta); the first three are
# colour-blind safe all-pairs. Line styles differ too, so overlapping curves stay visible.
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
STYLES = ("-", (0, (5, 2)), (0, (1, 1.5)), "-.", (0, (3, 1, 1, 1)))
WIDTHS = (2.6, 2.0, 2.2, 1.8, 1.8)
INK, MUTED, GRID = "#1b1b1a", "#6b6a66", "#e6e5e1"
MOD_NAMES = {"E": "E", "P": "P", "D": "D"}


def short_labels(keys):
    """Short display label per run: the engine, plus the settings that tell apart runs of the
    same engine (and the domain-run settings, when runs come from several domain runs)."""
    parts = {k: k.split("/") for k in keys}               # [domain?, engine, fit run]
    out = {}
    for k, p in parts.items():
        eng, toks = p[-2], p[-1].split("_")
        same = [q for q in parts.values() if q[-2] == eng]
        diff = [t for t in toks if any(t not in q[-1].split("_") for q in same)] if len(same) > 1 else []
        lab = " ".join([eng] + diff)
        if len(p) == 3 and len({q[0] for q in parts.values() if len(q) == 3}) > 1:
            dtoks = [t for t in p[0].split("_")
                     if any(t not in q[0].split("_") for q in parts.values() if len(q) == 3)]
            lab += " (" + " ".join(dtoks) + ")"
        out[k] = lab
    if len(set(out.values())) < len(out):                 # fall back to the full path
        return {k: k for k in keys}
    return out


def _style_axes(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
DEFAULT_GRID = np.linspace(0.01, 0.99, 100)


def resolve_runs(output, dataset, given, domain_run=None):
    """{label: run folder} for `<engine>/<run>` (inside the domain run) or `<domain>/<engine>/<run>`;
    labels are the runs as given."""
    dirs = {}
    for r in given:
        r = r.strip("/")
        if r.count("/") == 1:
            domain_run = resolve_domain_run(output, dataset, domain_run)
            full = f"{domain_run}/{r}"
        elif r.count("/") == 2:
            full = r
        else:
            raise ValueError(f"run {r!r}: expected <engine>/<fit run> or "
                             f"<domain run>/<engine>/<fit run>")
        d = os.path.join(output, dataset, "lineage_fit", full)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"no fit run {d}")
        dirs[full] = d
    return dirs


def out_tag(dirs):
    """(domain run or None, output folder name) of a comparison."""
    doms = {k.split("/", 1)[0] for k in dirs}
    if len(doms) == 1:
        return doms.pop(), ":".join(k.split("/", 1)[1].replace("/", "+") for k in dirs)
    return None, ":".join(k.replace("/", "+") for k in dirs)


def lineage_codes(dataset, tool, dirs, lineages=None):
    """Codes (file stems) of dataset/tool present in every run, optionally only some lineages."""
    sets = [{os.path.basename(f)[:-5] for f in
             glob.glob(os.path.join(d, f"{dataset}-{tool}-*.h5ad"))}
            for d in dirs.values()]
    codes = sorted(set.intersection(*sets))
    if lineages:
        codes = [c for c in codes if c[len(f"{dataset}-{tool}-"):] in lineages]
    if not codes:
        raise FileNotFoundError(f"no {dataset}-{tool}-* fit present in every run of {list(dirs)}"
                                + (f" for lineages {lineages}" if lineages else ""))
    return codes


def spline_curves(a, u):
    """(G, P, 3) curves of a lineage_fit-style file (coefficients in the clamped B-spline basis)."""
    meta = a.uns["lineage_fit"]
    K = int(meta["K"])
    Bg = utils.bspline_basis(u, np.asarray(meta["knots"], dtype=np.float64), 3).toarray()
    coef = np.asarray(a.X, dtype=np.float64).reshape(a.n_obs, len(MODALITIES), K)
    return np.einsum("pk,gmk->gpm", Bg, coef)


def is_curve_file(a):
    return all(f"curve_{m}" in a.obsm for m in MODALITIES)


def grid_curves(a, u):
    """(G, P, 3) curves of a pyGAM-style file, interpolated to u if stored on another grid."""
    ua = np.asarray(a.uns["lineage_fit"]["u_grid"], dtype=np.float64)
    c = np.stack([np.asarray(a.obsm[f"curve_{m}"], dtype=np.float64) for m in MODALITIES], 2)
    if ua.shape == u.shape and np.allclose(ua, u):
        return c
    return np.apply_along_axis(lambda y: np.interp(u, ua, y), 1, c)


def load_curves(code, dirs):
    """Curves of every run on a common grid: {run: (G, P, 3)}, the grid, the files."""
    files = {k: ad.read_h5ad(os.path.join(d, f"{code}.h5ad")) for k, d in dirs.items()}
    first = next(iter(files))
    ref = files[first].obs_names
    for d, a in files.items():
        if not a.obs_names.equals(ref):
            raise ValueError(f"{d} and {first} fit files have different genes or gene order")
    grids = [f.uns["lineage_fit"]["u_grid"] for f in files.values() if is_curve_file(f)]
    u = np.asarray(grids[0], dtype=np.float64) if grids else DEFAULT_GRID
    curves = {d: grid_curves(a, u) if is_curve_file(a) else spline_curves(a, u)
              for d, a in files.items()}
    return u, curves, files


def compare(a, b, sd):
    """Row-wise agreement of curves a, b (n, P)."""
    d = a - b
    rmse = np.sqrt((d ** 2).mean(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        corr = (ac * bc).sum(1) / np.sqrt((ac ** 2).sum(1) * (bc ** 2).sum(1))
        rmse_sd = rmse / sd
    return dict(rmse_sd=rmse_sd, curve_corr=corr, rmse=rmse,
                amplitude_a=np.ptp(a, 1), amplitude_b=np.ptp(b, 1))


def fitted_axes(files, curves, j, m):
    """Genes with a curve in every run for modality m (pyGAM-style: fitted, i.e. finite lam)."""
    ok = np.ones(len(next(iter(files.values()))), dtype=bool)
    for a in files.values():
        if is_curve_file(a):
            ok &= np.isfinite(a.obs[f"lam_{m}"].to_numpy(float))
    for c in curves.values():
        ok &= np.all(np.isfinite(c[:, :, j]), axis=1)
    return np.flatnonzero(ok)


def null_quantiles(a, m, qs=(0.5, 0.95, 0.99)):
    """Quantiles of the pooled permutation null F of one fit file and modality (NaN if absent)."""
    key = f"F_null_{m}"
    if key not in a.obsm:
        return dict.fromkeys(qs, np.nan)
    pool = np.asarray(a.obsm[key], dtype=np.float64).ravel()
    pool = pool[np.isfinite(pool)]
    return dict(zip(qs, np.quantile(pool, qs))) if pool.size else dict.fromkeys(qs, np.nan)


def in_band(F, q):
    """F within [50th, 99th] percentile of a pooled null."""
    with np.errstate(invalid="ignore"):
        return (F >= q[0.5]) & (F <= q[0.99])


def f_metrics(s) -> dict:
    """F agreement of one pair on the axes of `s` (columns F_a, F_b, F_band)."""
    fa, fb = s.F_a.to_numpy(float), s.F_b.to_numpy(float)
    fin_a, fin_b = np.isfinite(fa), np.isfinite(fb)
    both = fin_a & fin_b
    pos = both & (fa > 0) & (fb > 0)
    out = dict(n_F_both=int(pos.sum()), n_F_mismatch=int((fin_a ^ fin_b).sum()),
               F_spearman=np.nan, logF_pearson=np.nan, logF_bias=np.nan, logF_mad=np.nan,
               n_F_band=0, logF_pearson_band=np.nan)
    if both.sum() >= 3:
        out["F_spearman"] = float(pd.Series(fa[both]).corr(pd.Series(fb[both]), method="spearman"))
    if pos.sum() >= 3:
        la, lb = np.log(fa[pos]), np.log(fb[pos])
        r = la - lb
        out.update(logF_pearson=float(np.corrcoef(la, lb)[0, 1]), logF_bias=float(np.median(r)),
                   logF_mad=float(np.median(np.abs(r - np.median(r)))))
        band = s.F_band.to_numpy(bool)[pos]
        out["n_F_band"] = int(band.sum())
        if band.sum() >= 3:
            out["logF_pearson_band"] = float(np.corrcoef(la[band], lb[band])[0, 1])
    return out


def plot_F(path, t, nulls, title=""):
    """log10 F_a vs log10 F_b, one row per pair and one column per modality."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = list(dict.fromkeys(t.pair))
    mods = [m for m in MODALITIES if (t.modality == m).any()]
    fig, axes = plt.subplots(len(pairs), len(mods), figsize=(3.3 * len(mods) + 0.6, 3.3 * len(pairs) + 0.5),
                             squeeze=False, constrained_layout=True)
    for i, pair in enumerate(pairs):
        ea, eb = pair.split(" vs ")
        for j, m in enumerate(mods):
            ax = axes[i, j]
            s = t[(t.pair == pair) & (t.modality == m)]
            ok = (s.F_a > 0) & (s.F_b > 0)
            x, y = np.log10(s.F_a[ok]), np.log10(s.F_b[ok])
            _style_axes(ax)
            ax.grid(axis="x", color=GRID, lw=0.8)
            if ok.any():
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                pad = 0.04 * (hi - lo)
                lo, hi = lo - pad, hi + pad
                ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, zorder=1)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
            ax.scatter(x, y, s=6, alpha=0.35, color=COLORS[0], linewidths=0, zorder=2)
            qa, qb = nulls[(ea, m)][0.95], nulls[(eb, m)][0.95]
            if np.isfinite(qa) and qa > 0:
                ax.axvline(np.log10(qa), color=COLORS[1], lw=1, alpha=0.8, zorder=1)
            if np.isfinite(qb) and qb > 0:
                ax.axhline(np.log10(qb), color=COLORS[1], lw=1, alpha=0.8, zorder=1)
            ax.set_aspect("equal", adjustable="box")
            r = f_metrics(s)
            ax.set_title(f"r = {r['logF_pearson']:.3f}   near-null r = {r['logF_pearson_band']:.3f}\n"
                         f"median ln(F ratio) = {r['logF_bias']:+.3f}", fontsize=8, color=MUTED,
                         loc="left")
            ax.set_xlabel(f"log10 F, {ea}", fontsize=9, color=INK)
            ax.set_ylabel(f"log10 F, {eb}", fontsize=9, color=INK)
            if i == 0:
                ax.annotate(f"modality {MOD_NAMES[m]}", (0.5, 1.0), xytext=(0, 34),
                            xycoords="axes fraction", textcoords="offset points", ha="center",
                            fontsize=11, fontweight="bold", color=INK)
    fig.suptitle(f"{title}\ngrey line: x = y   orange lines: 95th percentile of each engine's "
                 f"permutation null   near-null r: correlation on axes between the null's 50th "
                 f"and 99th percentiles",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot(path, u, curves, picks, genes, title=""):
    """Example axes: one row per modality, columns worst / middle / best disagreement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [m for m in MODALITIES if any(MODALITIES[j] == m for _, j, *_ in picks)]
    ncol = max(sum(1 for _, j, *_ in picks if MODALITIES[j] == m) for m in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.6 * ncol + 0.4, 2.7 * len(rows) + 0.9),
                             squeeze=False, constrained_layout=True)
    used = np.zeros_like(axes, dtype=bool)
    col = {m: 0 for m in rows}
    handles = None
    for i, j, tag, val, pair in picks:
        r = rows.index(MODALITIES[j])
        ax = axes[r, col[MODALITIES[j]]]
        used[r, col[MODALITIES[j]]] = True
        col[MODALITIES[j]] += 1
        _style_axes(ax)
        hs = []
        for k, (e, c) in enumerate(curves.items()):
            h, = ax.plot(u, c[i, :, j], color=COLORS[k % len(COLORS)], lw=WIDTHS[k % len(WIDTHS)],
                         ls=STYLES[k % len(STYLES)], label=e, solid_capstyle="round", zorder=3 + k)
            hs.append(h)
        handles = handles or hs
        ax.set_title(f"{genes[i]}  ·  {tag}", fontsize=10, color=INK, loc="left", fontweight="bold",
                     pad=17)
        ax.text(0, 1.025, f"rms diff/sd {val:.3f}  ({pair})", transform=ax.transAxes, fontsize=7.5,
                color=MUTED, va="bottom")
        ax.set_xlim(0, 1)
        if r == len(rows) - 1:
            ax.set_xlabel("u (lineage coordinate)", fontsize=9, color=INK)
        if col[MODALITIES[j]] == 1:
            ax.set_ylabel(f"modality {MOD_NAMES[MODALITIES[j]]}\nfitted value", fontsize=9,
                          color=INK)
    for ax in axes[~used]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    if handles:
        fig.legend(handles=handles, loc="outside upper right", ncol=len(handles), frameon=False,
                   fontsize=9, handlelength=3)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def sample_name(n_genes, seed):
    """Subfolder per axis sample: genes<n>_seed<s>, or genes-all (no sampling)."""
    return f"genes{n_genes}_seed{seed}" if n_genes else "genes-all"


def run(dataset, tool, run_names, lineages=None, output=OUTPUT, domain_run=None, n_genes=500,
        n_plot=9, seed=0):
    dirs = resolve_runs(output, dataset, run_names, domain_run)
    dom, tag = out_tag(dirs)
    if dom:                                         # shared domain run: drop it from the keys
        dirs = {k.split("/", 1)[1]: v for k, v in dirs.items()}
    labels = short_labels(list(dirs))               # display names in tables and plots
    base = os.path.join(output, dataset, "compare_pygam", *([dom] if dom else []), tag,
                        sample_name(n_genes, seed))
    write_config(base, stage="compare_pygam", dataset=dataset, tool=tool,
                      domain_run=dom, runs=list(dirs), labels=labels,
                      config=dict(n_genes=n_genes, n_plot=n_plot, seed=seed))
    dirs = {labels[k]: v for k, v in dirs.items()}
    return {code: run_one(code, dirs, os.path.join(base, code), n_genes, n_plot, seed)
            for code in lineage_codes(dataset, tool, dirs, lineages)}


def run_one(code, dirs, out_dir, n_genes=500, n_plot=9, seed=0):
    u, curves, files = load_curves(code, dirs)
    engines = list(dirs)                            # run labels
    pairs = list(itertools.combinations(engines, 2))
    # sd reference: the first fit carrying the effective sample size N (else n) and rss0
    g = next((files[e] for e in engines if "N" in files[e].uns["lineage_fit"]),
             files[engines[0]])
    genes = np.asarray(g.obs_names.astype(str))
    meta = g.uns["lineage_fit"]
    N = float(meta["N"] if "N" in meta else meta["n"])
    rng = np.random.default_rng(seed)

    rows, nulls = [], {}
    for j, m in enumerate(MODALITIES):
        fitted = fitted_axes(files, curves, j, m)
        if fitted.size == 0:
            continue
        idx = np.sort(rng.choice(fitted, size=min(n_genes, fitted.size), replace=False)) \
            if n_genes else fitted
        sd = np.sqrt(np.maximum(g.obs[f"rss0_{m}"].to_numpy(float)[idx], 0) / N)
        edf = {e: files[e].obs[f"edf_{m}"].to_numpy(float)[idx] for e in engines}
        F = {e: files[e].obs[f"F_{m}"].to_numpy(float)[idx] for e in engines}
        for e in engines:
            nulls[(e, m)] = null_quantiles(files[e], m)
        for a, b in pairs:
            band = in_band(F[a], nulls[(a, m)]) | in_band(F[b], nulls[(b, m)])
            rows.append(pd.DataFrame(dict(
                gene=genes[idx], gene_idx=idx, modality=m, pair=f"{a} vs {b}",
                **compare(curves[a][idx, :, j], curves[b][idx, :, j], sd),
                edf_a=edf[a], edf_b=edf[b], F_a=F[a], F_b=F[b], F_band=band)))
    if not rows:
        raise ValueError(f"{code}: no axis has a curve in every run")
    t = pd.concat(rows, ignore_index=True)
    t["edf_diff"] = t["edf_a"] - t["edf_b"]
    with np.errstate(divide="ignore", invalid="ignore"):
        t["log_F_ratio"] = np.where((t.F_a > 0) & (t.F_b > 0), np.log(t.F_a / t.F_b), np.nan)

    summary = pd.DataFrame([dict(
        pair=pair, modality=m, n_axes=len(s), rmse_sd_median=s.rmse_sd.median(),
        rmse_sd_q90=s.rmse_sd.quantile(0.9), frac_rmse_sd_lt_0_1=float((s.rmse_sd.dropna() < 0.1).mean()),
        curve_corr_median=s.curve_corr.median(), abs_edf_diff_median=s.edf_diff.abs().median(),
        abs_edf_diff_max=s.edf_diff.abs().max(), **f_metrics(s))
        for pair, sp in t.groupby("pair", sort=False)
        for m, s in [*sp.groupby("modality", sort=False), ("all", sp)]])

    os.makedirs(out_dir, exist_ok=True)
    t.drop(columns="gene_idx").to_csv(os.path.join(out_dir, "curves.tsv"), sep="\t", index=False)
    summary.to_csv(os.path.join(out_dir, "summary.tsv"), sep="\t", index=False)

    # examples: per modality, axes spread over the worst disagreement across all pairs
    worst = (t[t.rmse_sd.notna()].sort_values("rmse_sd", ascending=False)
             .drop_duplicates(["gene_idx", "modality"]))
    picks = []
    for j, m in enumerate(MODALITIES):
        s = worst[worst.modality == m]
        if s.empty:
            continue
        pos = np.unique(np.linspace(0, len(s) - 1, max(1, n_plot // 3)).round().astype(int))
        for p in pos:
            tag = "worst" if p == 0 else ("best" if p == len(s) - 1 else "middle")
            r = s.iloc[p]
            picks.append((int(r.gene_idx), j, tag, float(r.rmse_sd), r.pair))
    n_s = "all" if not n_genes else n_genes
    plot(os.path.join(out_dir, "curves.png"), u, curves, picks, genes,
         f"{code}: example axes, worst to best disagreement (rms curve difference / data sd)")
    plot_F(os.path.join(out_dir, "F_scatter.png"), t, nulls,
           f"{code}: observed F per pair of engines ({n_s} axes per modality)")

    print(f"[compare] {code}: {', '.join(engines)}")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[compare] wrote {out_dir}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--tool", required=True, choices=TOOLS)
    p.add_argument("--runs", nargs="+", required=True,
                   help="fit runs to compare (>= 2): <engine>/<fit run> inside --domain-run, or "
                        "<domain run>/<engine>/<fit run>")
    p.add_argument("--domain-run", default=None,
                   help="domain run of the <engine>/<fit run> entries (default: the only one)")
    p.add_argument("--lineage", nargs="+", default=None,
                   help="lineage name(s) to compare (default: every lineage present in all runs)")
    p.add_argument("--output", default=OUTPUT)
    p.add_argument("--n-genes", type=int, default=500, help="axes sampled per modality (0 = all)")
    p.add_argument("--n-plot", type=int, default=9, help="example axes in curves.png")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if len(a.runs) < 2:
        p.error("--runs needs at least two runs")
    try:
        run(a.dataset, a.tool, a.runs, a.lineage, a.output, a.domain_run, a.n_genes, a.n_plot,
            a.seed)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e}")
