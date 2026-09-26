"""
greta_gating.py -- GRETA gating module.

For every lineage l, gene g and modality m (E, P, D) decides whether the signal
is dynamic along the ordering. Output:
  * a long table (lineage, gene, modality) with detection rate, weighted R^2,
    effective degrees of freedom, F-test p/q-values, amplitude, SNR, dynamic flag;
  * the list of selected genes per lineage (dynamic in the selection modality,
    top-N by R^2);
  * the dynamicity profile of each selected gene (e.g. "E+P+D-");
  * the lineage domains (cells kept and their coordinate u in [0,1]), to be
    reused by the curve-fitting module.

Design choices (see GRETA supplementary, Requirements R1-R3):
  * R3 (equivariance): curves are fitted on the lineage-weighted empirical CDF of
    the pseudotime, u_l(c) = F_l(tau(c)), not on tau. u is invariant to any strictly
    increasing transformation of tau, so the fit is equivariant by construction.
  * Domain I_l: cells with q_lo <= F_l <= q_hi, rescaled affinely to [0,1].
  * Smoother: weighted P-spline (cubic B-splines + 2nd-order difference penalty,
    Eilers & Marx 1996), i.e. the same model family as pygam's LinearGAM, solved in
    closed form for all genes at once (the design matrix and weights are shared
    across genes within a lineage). Smoothing parameter chosen per gene by weighted GCV.
  * Gating = significance (F-test spline vs weighted constant, BH-FDR) AND effect
    size (weighted R^2 above a permutation-null threshold). With thousands of cells
    almost everything is significant, so the effect-size criterion is the real filter.
    p-values are approximate with soft weights (n_eff used): use as a filter, not inference.

Expected inputs: log-normalised expression; GAGAM promoter / distal activities as
produced by your pipeline. All matrices must share the same cells, in the same order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.interpolate import BSpline


# --------------------------------------------------------------------------- config
@dataclass
class GatingConfig:
    q_lo: float = 0.025               # lower weighted quantile of the lineage domain
    q_hi: float = 0.975               # upper weighted quantile of the lineage domain
    w_min: float = 1e-3               # cells with w(c,l) below this are dropped (speed)
    min_detect: float = 0.05          # weighted fraction of cells with signal > 0
    n_basis: int = 10                 # number of B-spline basis functions
    degree: int = 3
    diff_order: int = 2
    lambdas: np.ndarray = field(default_factory=lambda: np.logspace(-3, 4, 15))
    alpha: float = 0.05               # FDR threshold
    r2_min: float | None = None       # fixed R^2 threshold; None -> permutation null
    n_perm_genes: int = 300           # genes sampled for the null
    n_perm_reps: int = 5              # permutations per sampled gene set
    null_quantile: float = 0.99
    n_top: int = 1000                 # genes kept per lineage
    selection_modality: str = "E"
    chunk_size: int = 2000
    n_grid: int = 100                 # grid used to measure amplitude
    seed: int = 0


# --------------------------------------------------------------------------- domain
def weighted_ecdf(tau: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mid-point weighted ECDF of tau under weights w; ties share the same value."""
    order = np.argsort(tau, kind="mergesort")
    t_s, w_s = tau[order], w[order]
    cw = np.cumsum(w_s)
    mid = (cw - 0.5 * w_s) / cw[-1]
    _, inv = np.unique(t_s, return_inverse=True)
    num = np.bincount(inv, weights=mid * w_s)
    den = np.bincount(inv, weights=w_s)
    tied = np.where(den[inv] > 0, num[inv] / np.maximum(den[inv], 1e-300), mid)
    F = np.empty_like(tied)
    F[order] = tied
    return F


def lineage_domain(tau: np.ndarray, w: np.ndarray, cfg: GatingConfig):
    """Cells of the lineage domain I_l and their coordinate u in [0,1]."""
    F = weighted_ecdf(tau, w)
    keep = (w >= cfg.w_min) & (F >= cfg.q_lo) & (F <= cfg.q_hi)
    idx = np.flatnonzero(keep)
    u = (F[idx] - cfg.q_lo) / (cfg.q_hi - cfg.q_lo)
    return idx, np.clip(u, 0.0, 1.0), w[idx]


# --------------------------------------------------------------------------- P-spline
def bspline_basis(u: np.ndarray, n_basis: int, degree: int) -> np.ndarray:
    inner = np.linspace(0.0, 1.0, n_basis - degree + 1)
    t = np.concatenate([np.zeros(degree), inner, np.ones(degree)])
    return BSpline.design_matrix(np.clip(u, 0.0, 1.0), t, degree).toarray()


class WeightedPSpline:
    """Weighted P-spline shared by all genes of one lineage (closed-form, vectorised)."""

    def __init__(self, u, w, cfg: GatingConfig):
        self.cfg = cfg
        self.w = w
        self.sw = w.sum()
        self.n_eff = self.sw ** 2 / np.sum(w ** 2)
        self.B = bspline_basis(u, cfg.n_basis, cfg.degree)
        self.Bg = bspline_basis(np.linspace(0, 1, cfg.n_grid), cfg.n_basis, cfg.degree)
        D = np.diff(np.eye(cfg.n_basis), n=cfg.diff_order, axis=0)
        P = D.T @ D
        self.G = self.B.T @ (self.B * w[:, None])                  # B'WB
        self.inv = [np.linalg.inv(self.G + lam * P) for lam in cfg.lambdas]
        self.edf = np.array([np.trace(Mi @ self.G) for Mi in self.inv])

    def fit(self, Y: np.ndarray) -> dict:
        """Y: cells x genes (dense). Returns per-gene statistics and grid curves."""
        w, sw, G = self.w, self.sw, self.G
        BtWY = self.B.T @ (Y * w[:, None])                        # K x genes
        yWy = np.einsum("ij,ij,i->j", Y, Y, w)
        sWy = w @ Y
        rss0 = np.maximum(yWy - sWy ** 2 / sw, 0.0)

        best_gcv = np.full(Y.shape[1], np.inf)
        best_rss = np.zeros(Y.shape[1])
        best_edf = np.zeros(Y.shape[1])
        best_beta = np.zeros((self.cfg.n_basis, Y.shape[1]))
        for Mi, edf in zip(self.inv, self.edf):
            beta = Mi @ BtWY
            rss = yWy - 2 * np.sum(beta * BtWY, 0) + np.sum(beta * (G @ beta), 0)
            rss = np.maximum(rss, 0.0)
            gcv = (rss / sw) / (1.0 - edf / self.n_eff) ** 2
            better = gcv < best_gcv
            best_gcv[better] = gcv[better]
            best_rss[better] = rss[better]
            best_edf[better] = edf
            best_beta[:, better] = beta[:, better]

        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(rss0 > 0, 1.0 - best_rss / rss0, 0.0)
            df1 = np.maximum(best_edf - 1.0, 1e-8)
            df2 = np.maximum(self.n_eff - best_edf, 1.0)
            F = ((rss0 - best_rss) / df1) / (best_rss / df2)
            pval = stats.f.sf(F, df1, df2)
        pval = np.where(np.isfinite(pval), pval, 1.0)
        curves = self.Bg @ best_beta                              # grid x genes
        amp = curves.max(0) - curves.min(0)
        sd = np.sqrt(best_rss / sw)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(sd > 0, amp / sd, 0.0)
        return dict(r2=r2, edf=best_edf, F=F, pval=pval, amplitude=amp, snr=snr)


# --------------------------------------------------------------------------- helpers
def _dense(X, idx_cells, idx_genes):
    sub = X[idx_cells][:, idx_genes]
    return np.asarray(sub.toarray() if sparse.issparse(sub) else sub, dtype=np.float64)


def _bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def align_modalities(modalities: dict) -> tuple[dict, np.ndarray]:
    """modalities: {name: (matrix cells x genes, gene_names)} -> common genes, same order."""
    common = None
    for _, (_, genes) in modalities.items():
        s = set(map(str, genes))
        common = s if common is None else common & s
    common = np.array(sorted(common))
    out = {}
    for m, (X, genes) in modalities.items():
        pos = pd.Index(map(str, genes)).get_indexer(common)
        out[m] = X[:, pos] if not sparse.issparse(X) else X.tocsc()[:, pos].tocsr()
    return out, common


# --------------------------------------------------------------------------- main
@dataclass
class GatingResult:
    table: pd.DataFrame                   # lineage x gene x modality statistics
    selected: dict                        # lineage -> list of genes
    profiles: pd.DataFrame                # lineage, gene, profile (e.g. "E+P+D-")
    thresholds: pd.DataFrame              # lineage, modality, r2 threshold
    domains: dict                         # lineage -> dict(idx, u, w)

    def summary(self) -> pd.DataFrame:
        t = self.table
        dyn = t[t.dynamic].groupby(["lineage", "modality"]).size().unstack(fill_value=0)
        tested = t.groupby(["lineage", "modality"]).size().unstack(fill_value=0)
        return pd.concat({"tested": tested, "dynamic": dyn}, axis=1)


def run_gating(tau, W: pd.DataFrame, modalities: dict, cfg: GatingConfig | None = None,
               verbose: bool = True) -> GatingResult:
    """
    tau        : (n_cells,) pseudotime from ATLAS
    W          : DataFrame (n_cells x lineages) with fate probabilities w(c,l)
    modalities : {"E": (X_E, genes_E), "P": (X_P, genes_P), "D": (X_D, genes_D)}
                 matrices cells x genes (dense or scipy sparse), same cell order as tau/W
    """
    cfg = cfg or GatingConfig()
    rng = np.random.default_rng(cfg.seed)
    tau = np.asarray(tau, dtype=np.float64)
    mats, genes = align_modalities(modalities)
    n_genes = len(genes)
    records, thr_records, domains = [], [], {}

    for lin in W.columns:
        w_all = np.asarray(W[lin], dtype=np.float64)
        idx, u, w = lineage_domain(tau, w_all, cfg)
        domains[lin] = dict(idx=idx, u=u, w=w)
        model = WeightedPSpline(u, w, cfg)
        if verbose:
            print(f"[{lin}] cells in domain: {len(idx)}  n_eff: {model.n_eff:.0f}")

        for m, X in mats.items():
            stats_m = {k: np.zeros(n_genes) for k in
                       ["detect", "r2", "edf", "F", "pval", "amplitude", "snr"]}
            for s in range(0, n_genes, cfg.chunk_size):
                gi = np.arange(s, min(s + cfg.chunk_size, n_genes))
                Y = _dense(X, idx, gi)
                stats_m["detect"][gi] = (w @ (Y > 0)) / w.sum()
                res = model.fit(Y)
                for k, v in res.items():
                    stats_m[k][gi] = v

            tested = stats_m["detect"] >= cfg.min_detect
            q = np.ones(n_genes)
            q[tested] = _bh(stats_m["pval"][tested])

            # permutation null for R^2 (breaks the cell-order / signal link)
            if cfg.r2_min is None:
                pool = np.flatnonzero(tested)
                pick = rng.choice(pool, size=min(cfg.n_perm_genes, len(pool)), replace=False)
                Y = _dense(X, idx, pick)
                null = [model.fit(Y[rng.permutation(len(idx))])["r2"]
                        for _ in range(cfg.n_perm_reps)]
                thr = float(np.quantile(np.concatenate(null), cfg.null_quantile)) if len(pick) else np.inf
            else:
                thr = cfg.r2_min
            thr_records.append(dict(lineage=lin, modality=m, r2_threshold=thr))

            dynamic = tested & (q < cfg.alpha) & (stats_m["r2"] >= thr)
            records.append(pd.DataFrame(dict(lineage=lin, gene=genes, modality=m,
                                             tested=tested, qval=q, dynamic=dynamic,
                                             **stats_m)))
            if verbose:
                print(f"   {m}: tested {tested.sum():>6}  dynamic {dynamic.sum():>6}  "
                      f"R2 thr {thr:.3f}")

    table = pd.concat(records, ignore_index=True)

    # selection + dynamicity profiles
    selected, prof_rows = {}, []
    mods = list(mats.keys())
    for lin in W.columns:
        t = table[table.lineage == lin]
        sel = t[(t.modality == cfg.selection_modality) & t.dynamic]
        sel = sel.sort_values("r2", ascending=False).head(cfg.n_top)
        selected[lin] = sel.gene.tolist()
        wide = t.pivot(index="gene", columns="modality", values="dynamic").loc[selected[lin]]
        for g, row in wide.iterrows():
            prof_rows.append(dict(lineage=lin, gene=g,
                                  profile="".join(f"{m}{'+' if row[m] else '-'}" for m in mods)))
    profiles = pd.DataFrame(prof_rows, columns=["lineage", "gene", "profile"])

    return GatingResult(table, selected, profiles, pd.DataFrame(thr_records), domains)


