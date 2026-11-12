"""S3a Lineage Fit with mgcv-rust as the smoother: same model as lineage_fit.py, other engine.

Model (identical to lineage_fit.py)
    y_c = f(u_c) + e_c, weights w_c = w~_c * N, f a cubic B-spline with K basis functions on
    clamped uniform knots over [0, 1], penalty int f''(u)^2 du (O'Sullivan, order 2), lambda
    chosen by REML with the scale profiled out. F, RSS0, R2, sigma2, detect, mean, the support
    checks, the permutations and the output layout are those of lineage_fit.py.

What changes
    * lambda: continuous Newton REML (mgcv `gam(..., method="REML")`) instead of the 60-point
      grid. `lam` is mgcv-rust's lambda, on mgcv's penalty scaling: it is NOT comparable with the
      `lam` of lineage_fit.py (compare `edf`). `lam_edge` is reused as "the REML optimiser did
      not converge" -- there is no grid edge here.
    * one fit per gene, per modality, per permutation, from the raw cells (no sufficient
      statistics): G x 3 x (1 + n_perm) fits per lineage. Use --n-jobs.
    * penalty_order 3 is not available: mgcv-rust's Python API does not expose mgcv's `m`.

How the basis is matched exactly
    mgcv's bs="bs" puts uniform knots on [min x - 0.1% range, max x + 0.1% range]. Two cells of
    negligible weight are added at x = PAD and 1 - PAD, so that range is exactly [0, 1], and u
    is clipped to [PAD, 1 - PAD] (PAD ~ 0.001; only cells with u < 0.001 or > 0.999 move, by
    less than 0.001). The spline space is then the one of lineage_fit.py, and the coefficients
    are mapped back to its clamped B-spline basis by least squares on a grid (exact, up to
    rounding), so `X` of the h5ad has the same meaning as in lineage_fit.py.

Outputs go to <output>/<dataset>/lineage_fit/<domain run>/mgcv/<fit run>/ (<code>.h5ad,
config.json, fit.tsv), so the two engines never overwrite each other.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import sparse

import utils
from lineage import OUTPUT, TOOLS, LineageDomain, fmt, resolve_domain_run, write_config
from lineage_fit import (DEGREE, MODALITIES, TABLE_COLUMNS, BasisSupportError, FitConfig,
                         LineageBasis, LineageFit, _lineage_files, _mudata_path, _row, fit_dir,
                         draw_permutations, remove, write_table)

ENGINE = "mgcv-rust"
RUN_ENGINE = "mgcv"                       # engine folder name under lineage_fit/<domain run>/
TABLE = "fit.tsv"
_EXT = 0.001                              # mgcv smooth.construct.bs.smooth.spec range extension
PAD = _EXT / (1.0 + 2.0 * _EXT)           # [PAD, 1-PAD] extended by 0.1% each side = [0, 1]
PAD_WEIGHT = 1e-10                        # relative to the mean cell weight
GRID_PER_BASIS = 8                        # grid points per basis function for the coef mapping


@dataclass
class MgcvFitConfig(FitConfig):
    """FitConfig plus the engine settings. n_lambda is kept (and recorded) but unused."""
    n_jobs: int = 1
    method: str = "REML"
    chunk: int = 64                       # genes per job

    def __post_init__(self):
        super().__post_init__()
        if self.penalty_order != 2:
            raise ValueError("mgcv-rust exposes only the second-derivative penalty (mgcv bs='bs' "
                             f"default m=c(3,2)); penalty_order={self.penalty_order} is not "
                             "available with this engine -- use lineage_fit.py")
        if self.method not in ("REML", "fREML"):
            raise ValueError(f"method must be 'REML' or 'fREML', got {self.method!r}")
        if int(self.n_jobs) == 0:
            raise ValueError("n_jobs must be >= 1 or negative (joblib convention)")

    def to_record(self) -> dict:
        d = super().to_record()
        d["engine"] = ENGINE
        return d


def engine_version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("mgcv-rust")
    except PackageNotFoundError:
        return "unknown"


# ------------------------------------------------------------------------- one gene
class _Design:
    """Per-lineage inputs shared by every fit: padded x and w, and the coefficient map grid."""

    def __init__(self, basis: LineageBasis):
        self.n, self.K = basis.n, basis.K
        self.x = np.clip(basis.u, PAD, 1.0 - PAD)
        self.w = basis.w
        self.pad_w = PAD_WEIGHT * float(basis.w.mean())
        self.grid = np.linspace(PAD, 1.0 - PAD, GRID_PER_BASIS * basis.K)
        Bg = utils.bspline_basis(self.grid, basis.knots, DEGREE).toarray()
        self.Bg_pinv = np.linalg.pinv(Bg)                     # K x n_grid

    def check(self, knots) -> float:
        """Guard: mgcv-rust's bs design must span our B-spline basis (catches a changed knot rule)."""
        from mgcv_rust import Gam
        X, W = self.padded(self.x, self.w)
        y = np.random.default_rng(0).normal(size=X.shape[0])
        g = Gam(k_default=self.K, predictor_basis_map={"x0": "bs"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.fit(X, y, sample_weight=W)
        D = np.asarray(g.get_design_matrix(), dtype=np.float64)[:self.n]
        Q, _ = np.linalg.qr(utils.bspline_basis(self.x, knots, DEGREE).toarray())
        resid = float(np.abs(D - Q @ (Q.T @ D)).max() / max(np.abs(D).max(), 1.0))
        if not resid < 1e-8:
            raise RuntimeError(f"mgcv-rust {engine_version()}: its bs basis does not span the "
                               f"lineage_fit.py basis (relative residual {resid:.2e}); the knot "
                               f"rule changed -- pin mgcv-rust==0.23.2")
        return resid

    def padded(self, x, w):
        X = np.concatenate([x, [PAD, 1.0 - PAD]]).reshape(-1, 1)
        W = np.concatenate([w, [self.pad_w, self.pad_w]])
        return X, W


def _fit_one(X, y, W, n, K, method, want_curve):
    """One mgcv-rust fit. Returns rss, edf (intercept included), lambda, converged, curve(grid)."""
    from mgcv_rust import Gam
    g = Gam(k_default=K, predictor_basis_map={"x0": "bs"}, method=method)
    yp = np.concatenate([y, [0.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.fit(X, yp, sample_weight=W)
    f = np.asarray(g.predict(X[:n]), dtype=np.float64)
    r = y - f
    rss = float(np.dot(W[:n], r * r))
    edf = 1.0 + float(np.sum(g.edf_))
    lam = float(np.asarray(g.lambda_).ravel()[0])
    conv = g.converged_ is not False
    return rss, edf, lam, conv, (g if want_curve else None)


def _fit_block(Yb, design: _Design, perms, method):
    """Genes of one block (n x c dense): observed fit, coefficients and permutation F."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    n, K, c = design.n, design.K, Yb.shape[1]
    w, sw = design.w, float(design.w.sum())
    out = dict(lam=np.full(c, np.nan), edge=np.zeros(c, bool), edf=np.full(c, np.nan),
               rss=np.full(c, np.nan), beta=np.full((K, c), np.nan),
               F_null=np.full((c, len(perms)), np.nan), n_fail=0, n_noconv=0)
    X, W = design.padded(design.x, w)
    Xg = design.grid.reshape(-1, 1)
    for j in range(c):
        y = np.ascontiguousarray(Yb[:, j], dtype=np.float64)
        s = float(w @ y)
        rss0 = max(float(w @ (y * y)) - s * s / sw, 0.0)
        if not rss0 > 0:                                   # constant gene: f = mean, F undefined
            out["beta"][:, j] = s / sw                     # B-splines sum to one
            out["rss"][j], out["edf"][j] = 0.0, np.nan
            continue
        try:
            rss, edf, lam, conv, g = _fit_one(X, y, W, n, K, method, True)
        except Exception:
            out["n_fail"] += 1
            continue
        out["rss"][j], out["edf"][j], out["lam"][j], out["edge"][j] = rss, edf, lam, not conv
        out["n_noconv"] += int(not conv)
        out["beta"][:, j] = design.Bg_pinv @ np.asarray(g.predict(Xg), dtype=np.float64)
        for b, perm in enumerate(perms):                   # permute (u, w) against y
            wp = w[perm]
            sp = float(wp @ y)
            rss0_p = max(float(wp @ (y * y)) - sp * sp / sw, 0.0)   # RSS0 under permuted w
            Xp, Wp = design.padded(design.x[perm], wp)
            try:
                rss_p, edf_p, _, _, _ = _fit_one(Xp, y, Wp, n, K, method, False)
            except Exception:
                continue
            out["F_null"][j, b] = utils.f_ratio(rss0_p, rss_p, edf_p, n)
    return out


# ----------------------------------------------------------------------- modality
def _blocks(Yl, chunk):
    Yc = Yl.tocsc() if sparse.issparse(Yl) else np.asarray(Yl)
    for s in range(0, Yc.shape[1], chunk):
        B = Yc[:, s:s + chunk]
        yield s, (B.toarray() if sparse.issparse(B) else np.asarray(B, dtype=np.float64))


def fit_modality(basis: LineageBasis, Y, rows, perms, cfg: MgcvFitConfig) -> dict:
    """Same contract as lineage_fit.fit_modality (STATS arrays, beta K x G, F_null G x B)."""
    from joblib import Parallel, delayed

    n, sw = basis.n, basis.sw
    Yl = utils.row_slice(Y, rows)
    st = utils.weighted_sufficient_stats(Yl, None, basis.BW, basis.w, detect=True)
    rss0 = np.maximum(st["yy"] - st["s"] ** 2 / sw, 0.0)
    design = _Design(basis)
    starts, blocks = zip(*_blocks(Yl, int(cfg.chunk))) if Yl.shape[1] else ((), ())
    res = Parallel(n_jobs=int(cfg.n_jobs), backend="loky")(
        delayed(_fit_block)(Yb, design, perms, cfg.method) for Yb in blocks)
    G = Yl.shape[1]
    lam, edge, edf, rss = (np.full(G, np.nan), np.zeros(G, bool), np.full(G, np.nan),
                           np.full(G, np.nan))
    beta, F_null = np.full((basis.K, G), np.nan), np.full((G, len(perms)), np.nan)
    n_fail = n_noconv = 0
    for s, r in zip(starts, res):
        sl = slice(s, s + r["lam"].size)
        lam[sl], edge[sl], edf[sl], rss[sl] = r["lam"], r["edge"], r["edf"], r["rss"]
        beta[:, sl], F_null[sl] = r["beta"], r["F_null"]
        n_fail += r["n_fail"]
        n_noconv += r["n_noconv"]
    F = utils.f_ratio(rss0, rss, edf, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(rss0 > 0, 1.0 - rss / rss0, np.nan)
        sigma2 = rss / (n - edf)
    return dict(detect=st["det"] / sw, mean=st["s"] / sw, lam=lam, lam_edge=edge, edf=edf,
                rss=rss, rss0=rss0, r2=r2, sigma2=sigma2, F=F, beta=beta, F_null=F_null,
                n_fail=n_fail, n_noconv=n_noconv)


def fit_lineage(mats: dict, genes, domain: LineageDomain, N: float, has_link, code: str,
                cfg: MgcvFitConfig, ids: dict | None = None, timestamp: str = ""):
    """lineage_fit.fit_lineage with the mgcv-rust smoother. Raises BasisSupportError."""
    genes = pd.Index(genes).astype(str)
    rows = domain.rows
    K = int(domain.params["n_basis"])
    u, w = domain.u[rows], domain.weights[rows] * float(N)
    basis = LineageBasis(u, w, K, cfg.penalty_order, cfg.n_lambda, cfg.min_basis_mass_ratio,
                         cfg.max_cond_ratio)                 # same knots, B and support checks
    _Design(basis).check(basis.knots)
    perms = draw_permutations(basis.n, cfg.n_perm, cfg.seed, code)
    stats, F_null, coef = {}, {}, np.empty((len(genes), len(MODALITIES), K))
    diag = {}
    for j, m in enumerate(MODALITIES):
        res = fit_modality(basis, mats[m], rows, perms, cfg)
        coef[:, j, :] = res.pop("beta").T
        F_null[m] = res.pop("F_null")
        diag[m] = (res.pop("n_fail"), res.pop("n_noconv"))
        stats[m] = res
    fit = LineageFit(lineage=domain.lineage, code=code, genes=genes, K=K, order=cfg.penalty_order,
                     knots=basis.knots, lambda_grid=np.zeros(0), q_lo=float(domain.params["q_lo"]),
                     q_hi=float(domain.params["q_hi"]), N=float(N), n=basis.n, cfg=cfg,
                     stats=stats, coef=coef, F_null=F_null,
                     has_link=np.asarray(has_link, dtype=bool), support=dict(basis.support),
                     ids=dict(ids or {}), timestamp=timestamp)
    return fit, diag


def run_name(c: dict) -> str:
    """Name of an mgcv fit run, e.g. perm1000_mass0.5_cond-none_seed0_REML (the penalty order is
    fixed at 2 and n_lambda is not used by this engine, so they are not in the name)."""
    return (f"perm{fmt(c['n_perm'])}_mass{fmt(c['min_basis_mass_ratio'])}"
            f"_cond{fmt(c['max_cond_ratio'])}_seed{fmt(c['seed'])}_{c['method']}")


def fit_path(output: str, dataset: str, domain_run: str, fit_run: str, code: str) -> str:
    return os.path.join(fit_dir(output, dataset, domain_run, fit_run), f"{code}.h5ad")


def write_fit(fit: LineageFit, path: str, diag: dict) -> None:
    a = fit.anndata()
    u = a.uns["lineage_fit"]
    u["engine"], u["engine_version"] = ENGINE, engine_version()
    u["pad"], u["n_fit_failed"] = PAD, {m: int(diag[m][0]) for m in MODALITIES}
    u["n_not_converged"] = {m: int(diag[m][1]) for m in MODALITIES}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a.write_h5ad(path, compression="gzip")


# ---------------------------------------------------------------------------- run
def run(dataset: str, tool: str, output: str = OUTPUT, domain_run: str | None = None,
        **cfg) -> dict:
    """lineage_fit.run with the mgcv-rust engine; writes to lineage_fit/<domain run>/mgcv/."""
    import mudata as md

    config = MgcvFitConfig(**cfg)
    if tool not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, got {tool!r}")
    domain_run = resolve_domain_run(output, dataset, domain_run)
    fit_run = f"{RUN_ENGINE}/{run_name(asdict(config))}"
    out_dir = fit_dir(output, dataset, domain_run, fit_run)
    import mgcv_rust  # noqa: F401  -- fail before reading anything if the engine is missing
    src = _mudata_path(output, dataset, tool)
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} is missing --- run preprocessing/build_mudata.py "
                                f"--out {os.path.join(output, dataset)} --tool {tool} first")
    files = _lineage_files(output, dataset, tool, domain_run)
    mdata = md.read_h5mu(src)
    cells = pd.Index(mdata.obs_names).astype(str)
    loaded = []
    for f in files:
        dom, ids = LineageDomain.load(f)
        if not pd.Index(ids["obs_names"]).astype(str).equals(cells):
            raise ValueError(f"{f}: cell names differ from {src} (or are in a different order); "
                             f"re-run python lineage.py --dataset {dataset} --tool {tool}")
        if ids["dataset"] != dataset or ids["tool"] != tool:
            continue
        loaded.append((dom, ids))

    mats, genes = utils.modality_matrices(mdata)
    if "has_enhancer_link" not in mdata.mod["D"].var:
        raise KeyError(f"{src}: mod['D'].var has no 'has_enhancer_link' column")
    has_link = (mdata.mod["D"].var["has_enhancer_link"].astype(bool)
                .set_axis(mdata.mod["D"].var_names.astype(str)).reindex(genes, fill_value=False)
                .to_numpy(dtype=bool))
    N = float(mdata.n_obs)
    timestamp = datetime.now().isoformat(timespec="seconds")
    write_config(out_dir, stage="lineage_fit", engine=RUN_ENGINE, run=fit_run,
                      dataset=dataset, domain_run=domain_run, config=asdict(config),
                      engine_version=engine_version())

    rows = {}
    for dom, ids in loaded:
        code = ids["code"]
        K = int(dom.params["n_basis"])
        path = fit_path(output, dataset, domain_run, fit_run, code)
        r = dom.rows
        meta = dict(dataset=dataset, tool=tool, s2_timestamp=ids["timestamp"])
        if not dom.adequate:
            reasons = ["S2 inadequate: " + "; ".join(dom.metrics["reasons"])]
            tie = dict(max_tie_fraction=utils.max_tie_fraction(dom.u[r], dom.weights[r]))
            rows[code] = _row(code, dataset, tool, dom.lineage, "skipped", reasons, r.size, K,
                              config, ids["timestamp"], timestamp, tie)
            remove(path)
            print(f"[S3a/mgcv] {dom.lineage}: skipped ({reasons[0]})")
            continue
        try:
            fit, diag = fit_lineage(mats, genes, dom, N, has_link, code, config, meta, timestamp)
        except BasisSupportError as e:
            rows[code] = _row(code, dataset, tool, dom.lineage, "skipped", [e.reason], r.size, K,
                              config, ids["timestamp"], timestamp, e.info)
            remove(path)
            print(f"[S3a/mgcv] {dom.lineage}: skipped ({e.reason})")
            continue
        write_fit(fit, path, diag)
        rows[code] = _row(code, dataset, tool, dom.lineage, "fitted", [], fit.n, K, config,
                          ids["timestamp"], timestamp, fit.support)
        nc = "/".join(str(diag[m][1]) for m in MODALITIES)
        nf = "/".join(str(diag[m][0]) for m in MODALITIES)
        print(f"[S3a/mgcv] {dom.lineage}: K {K}, n {fit.n}, {len(genes)} genes, REML not "
              f"converged E/P/D {nc}, failed fits {nf}; wrote {path}")

    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(list(rows.values())), dataset, tool,
                TABLE_COLUMNS, codes=rows.keys())
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="S3a Lineage Fit, mgcv-rust engine")
    d = MgcvFitConfig()
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--tool", type=str, required=True, choices=TOOLS)
    p.add_argument("--output", type=str, default=OUTPUT)
    p.add_argument("--domain-run", type=str, default=None,
                   help="lineage domain run folder to fit (default: the only one there is)")
    p.add_argument("--n-perm", type=int, default=d.n_perm)
    p.add_argument("--min-basis-mass-ratio", type=float, default=d.min_basis_mass_ratio)
    p.add_argument("--max-cond-ratio", type=float, default=d.max_cond_ratio)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--method", type=str, default=d.method, choices=("REML", "fREML"))
    p.add_argument("--n-jobs", type=int, default=d.n_jobs,
                   help="parallel worker processes (joblib; -1 = all cores)")
    p.add_argument("--chunk", type=int, default=d.chunk, help="genes per job")
    a = p.parse_args()
    cfg = dict(n_perm=a.n_perm, min_basis_mass_ratio=a.min_basis_mass_ratio,
               max_cond_ratio=a.max_cond_ratio, seed=a.seed, method=a.method,
               n_jobs=a.n_jobs, chunk=a.chunk)
    try:
        run(a.dataset, a.tool, output=a.output, domain_run=a.domain_run, **cfg)
    except (FileNotFoundError, ValueError, KeyError, ImportError) as e:
        sys.exit(f"error: {e}")
