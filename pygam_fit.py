from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import utils
from lineage import OUTPUT, TOOLS, LineageDomain, fmt, resolve_domain_run, write_config
from lineage_fit import (MODALITIES, _lineage_files, _mudata_path, fit_dir,
                         draw_permutations, remove,  write_table)

ENGINE = "pygam"
TABLE = "fit.tsv"                        # one per fit run folder
STATS = ("detect", "mean", "lam", "lam_edge", "edf", "rss", "rss0", "r2", "sigma2", "F")
TABLE_COLUMNS = ["code", "dataset", "tool", "lineage", "status", "reasons", "n_cells", "n_genes",
                 "n_fitted_E", "n_fitted_P", "n_fitted_D", "n_splines", "objective", "n_perm",
                 "seed", "min_detect", "seconds", "s2_timestamp", "timestamp"]


@dataclass
class PygamConfig:
    n_splines: int = 20            # same basis size as K = 20 in S2
    objective: str = "GCV"         # pyGAM gridsearch criterion: GCV or UBRE
    lam_min: float = 1e-3
    lam_max: float = 1e5
    n_lam: int = 17
    n_perm: int = 20
    seed: int = 0
    min_detect: float = 0.05
    n_grid: int = 100
    n_jobs: int = 1
    chunk: int = 50                # genes per parallel task

    def __post_init__(self):
        if self.objective not in ("GCV", "UBRE"):
            raise ValueError(f"objective must be GCV or UBRE, got {self.objective!r}")
        if not 0 < self.lam_min < self.lam_max:
            raise ValueError(f"need 0 < lam_min < lam_max, got {self.lam_min}, {self.lam_max}")
        for name, low in (("n_splines", 5), ("n_lam", 2), ("n_perm", 1), ("n_grid", 2),
                          ("chunk", 1)):
            if int(getattr(self, name)) < low:
                raise ValueError(f"{name} must be >= {low}, got {getattr(self, name)}")
        if not 0.0 <= self.min_detect <= 1.0:
            raise ValueError(f"min_detect must be in [0, 1], got {self.min_detect}")

    @property
    def lam_grid(self) -> np.ndarray:
        return np.logspace(np.log10(self.lam_min), np.log10(self.lam_max), int(self.n_lam))


# ================================================================== one gene
def _gam_fit(x, y, w, cfg_d, lam_grid):
    """Weighted pyGAM fit; returns (rss, edf, lam, fitted model)."""
    from pygam import LinearGAM, s
    gam = LinearGAM(s(0, n_splines=cfg_d["n_splines"], spline_order=3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gam.gridsearch(x, y, weights=w, lam=lam_grid, objective=cfg_d["objective"],
                       progress=False)
    resid = y - gam.predict(x)
    return float(np.sum(w * resid * resid)), float(gam.statistics_["edof"]), \
        float(np.ravel(gam.lam)[0]), gam


def _fit_block(Y, u, w, perms, cfg_d, lam_grid, u_grid):
    """Fit the columns of a dense block Y (n x g); observed and permuted F, curves on u_grid."""
    n, g = Y.shape
    x, xg, sw = u[:, None], u_grid[:, None], w.sum()
    out = {k: np.full(g, np.nan) for k in ("lam", "edf", "rss", "rss0", "F")}
    out["lam_edge"] = np.zeros(g, dtype=bool)
    out["curve"] = np.full((g, u_grid.size), np.nan)
    out["F_null"] = np.full((g, len(perms)), np.nan)
    for j in range(g):
        y = Y[:, j]
        mean = float(w @ y / sw)
        rss0 = float(np.sum(w * (y - mean) ** 2))
        out["rss0"][j] = rss0
        out["curve"][j] = mean
        if not rss0 > 0:
            continue
        rss, edf, lam, gam = _gam_fit(x, y, w, cfg_d, lam_grid)
        out["rss"][j], out["edf"][j], out["lam"][j] = rss, edf, lam
        out["lam_edge"][j] = np.isclose(lam, lam_grid[0]) or np.isclose(lam, lam_grid[-1])
        out["F"][j] = utils.f_ratio(rss0, rss, edf, n)
        out["curve"][j] = gam.predict(xg)
        for b, perm in enumerate(perms):
            # the (u, w) pairs move together, so the weighted constant fit is recomputed too
            # (as in lineage_fit.py)
            up, wp = u[perm], w[perm]
            mp = float(wp @ y / sw)
            rss0p = float(np.sum(wp * (y - mp) ** 2))
            rssp, edfp, _, _ = _gam_fit(up[:, None], y, wp, cfg_d, lam_grid)
            out["F_null"][j, b] = utils.f_ratio(rss0p, rssp, edfp, n)
    return out


# =============================================================== one modality
def fit_modality(Y, rows, u, w, perms, cfg: PygamConfig, u_grid, gene_idx=None) -> dict:
    """All genes of one modality of one lineage, genes below min_detect left as NaN."""
    from joblib import Parallel, delayed

    Yl = utils.row_slice(Y, rows)
    Yl = Yl.tocsc() if sparse.issparse(Yl) else np.asarray(Yl, dtype=np.float64)
    G = Yl.shape[1]
    sw = w.sum()
    if sparse.issparse(Yl):
        ind = Yl.copy(); ind.data = (ind.data != 0).astype(np.float64)
        detect = np.asarray(ind.T @ w).ravel() / sw
        mean = np.asarray(Yl.T @ w).ravel() / sw
    else:
        detect = (w @ (Yl != 0)) / sw
        mean = (w @ Yl) / sw
    todo = np.flatnonzero(detect >= cfg.min_detect)
    if gene_idx is not None:
        todo = np.intersect1d(todo, gene_idx)
    cfg_d = dict(n_splines=cfg.n_splines, objective=cfg.objective)
    lam_grid = cfg.lam_grid
    chunks = [todo[i:i + cfg.chunk] for i in range(0, todo.size, cfg.chunk)]

    def block(idx):
        Yb = Yl[:, idx].toarray() if sparse.issparse(Yl) else Yl[:, idx]
        return _fit_block(np.asarray(Yb, dtype=np.float64), u, w, perms, cfg_d, lam_grid, u_grid)

    results = Parallel(n_jobs=cfg.n_jobs)(delayed(block)(idx) for idx in chunks)

    out = {k: np.full(G, np.nan) for k in ("lam", "edf", "rss", "rss0", "F")}
    out["lam_edge"] = np.zeros(G, dtype=bool)
    out["curve"] = np.repeat(mean[:, None], u_grid.size, axis=1)       # unfitted: flat at mean
    out["F_null"] = np.full((G, len(perms)), np.nan)
    for idx, res in zip(chunks, results):
        for k in out:
            out[k][idx] = res[k]
    n = u.size
    with np.errstate(divide="ignore", invalid="ignore"):
        out["r2"] = np.where(out["rss0"] > 0, 1.0 - out["rss"] / out["rss0"], np.nan)
        out["sigma2"] = out["rss"] / (n - out["edf"])
    out["detect"], out["mean"], out["n_fitted"] = detect, mean, int(todo.size)
    return out


def fit_lineage(mats, genes, domain, has_link, code, cfg: PygamConfig, ids, timestamp,
                gene_idx=None) -> ad.AnnData:
    rows = domain.rows
    u = domain.u[rows]
    w = domain.weights[rows] * rows.size                     # mean weight 1 (see module doc)
    q_lo, q_hi = float(domain.params["q_lo"]), float(domain.params["q_hi"])
    u_grid = utils.u_grid(q_lo, q_hi, cfg.n_grid)
    perms = draw_permutations(rows.size, cfg.n_perm, cfg.seed, code)
    obs, obsm, n_fitted = {}, {}, {}
    for m in MODALITIES:
        res = fit_modality(mats[m], rows, u, w, perms, cfg, u_grid, gene_idx)
        for s in STATS:
            obs[f"{s}_{m}"] = res[s]
        obsm[f"F_null_{m}"] = res["F_null"]
        obsm[f"curve_{m}"] = res["curve"]
        n_fitted[m] = res["n_fitted"]
    t = pd.DataFrame(obs, index=pd.Index(genes).astype(str))
    t["has_enhancer_link"] = np.asarray(has_link, dtype=bool)
    a = ad.AnnData(obs=t)
    for k, v in obsm.items():
        a.obsm[k] = np.asarray(v, dtype=np.float64)
    a.uns["lineage_fit"] = dict(
        code=code, dataset=ids["dataset"], tool=ids["tool"], lineage=domain.lineage,
        s2_timestamp=ids["s2_timestamp"], timestamp=timestamp, engine="pygam", n=int(rows.size),
        q_lo=q_lo, q_hi=q_hi, u_grid=u_grid, n_perm=int(cfg.n_perm), lam_grid=cfg.lam_grid,
        modalities=list(MODALITIES), config={k: v for k, v in asdict(cfg).items()},
        n_fitted=n_fitted)
    return a


def run_name(c: dict, n_genes=None) -> str:
    """Name of a pyGAM fit run, e.g. spl20_GCV_lam0.001-100000x17_perm20_det0.05_grid100_seed0;
    a gene subset adds _genes<n>."""
    name = (f"spl{fmt(c['n_splines'])}_{c['objective']}_lam{fmt(c['lam_min'])}-"
            f"{fmt(c['lam_max'])}x{fmt(c['n_lam'])}_perm{fmt(c['n_perm'])}"
            f"_det{fmt(c['min_detect'])}_grid{fmt(c['n_grid'])}_seed{fmt(c['seed'])}")
    return name + (f"_genes{int(n_genes)}" if n_genes else "")


def fit_path(output, dataset, domain_run, fit_run, code):
    return os.path.join(fit_dir(output, dataset, domain_run, fit_run), f"{code}.h5ad")


def run(dataset, tool, output=OUTPUT, n_genes=None, domain_run=None, **cfg) -> dict:
    """pyGAM lineage fit for every lineage of (dataset, tool) and one domain run (default: the
    only one). Writes lineage_fit/<domain run>/pygam/<fit run>/; a gene subset (n_genes) is
    part of the run name (_genes<n>)."""
    import mudata as md

    config = PygamConfig(**cfg)
    domain_run = resolve_domain_run(output, dataset, domain_run)
    fit_run = f"{ENGINE}/{run_name(asdict(config), n_genes)}"
    out_dir = fit_dir(output, dataset, domain_run, fit_run)
    src = _mudata_path(output, dataset, tool)
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} is missing")
    files = _lineage_files(output, dataset, tool, domain_run)
    mdata = md.read_h5mu(src)
    cells = pd.Index(mdata.obs_names).astype(str)
    loaded = []
    for f in files:
        dom, ids = LineageDomain.load(f)
        if not pd.Index(ids["obs_names"]).astype(str).equals(cells):
            raise ValueError(f"{f}: cell names differ from {src}")
        if ids["dataset"] == dataset and ids["tool"] == tool:
            loaded.append((dom, ids))

    mats, genes = utils.modality_matrices(mdata)
    has_link = (mdata.mod["D"].var["has_enhancer_link"].astype(bool)
                .set_axis(mdata.mod["D"].var_names.astype(str)).reindex(genes, fill_value=False)
                .to_numpy(dtype=bool))
    gene_idx = None
    if n_genes:                                    # benchmarking: a fixed random gene subset
        rng = np.random.default_rng(config.seed)
        gene_idx = np.sort(rng.choice(len(genes), size=min(int(n_genes), len(genes)),
                                      replace=False))
    timestamp = datetime.now().isoformat(timespec="seconds")
    write_config(out_dir, stage="lineage_fit", engine=ENGINE, run=fit_run, dataset=dataset,
                      domain_run=domain_run, config=asdict(config), n_genes=n_genes)
    rows = {}
    for dom, ids in loaded:
        code = ids["code"]
        path = fit_path(output, dataset, domain_run, fit_run, code)
        base = dict(code=code, dataset=dataset, tool=tool, lineage=dom.lineage,
                    n_cells=int(dom.rows.size), n_genes=len(genes), n_splines=config.n_splines,
                    objective=config.objective, n_perm=config.n_perm, seed=config.seed,
                    min_detect=config.min_detect, s2_timestamp=ids["timestamp"],
                    timestamp=timestamp)
        if not dom.adequate:
            rows[code] = dict(base, status="skipped",
                              reasons="S2 inadequate: " + "; ".join(dom.metrics["reasons"]))
            remove(path)
            print(f"[pyGAM] {dom.lineage}: skipped (S2 inadequate)")
            continue
        t0 = time.time()
        meta = dict(dataset=dataset, tool=tool, s2_timestamp=ids["timestamp"])
        a = fit_lineage(mats, genes, dom, has_link, code, config, meta, timestamp, gene_idx)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        a.write_h5ad(path, compression="gzip")
        nf = a.uns["lineage_fit"]["n_fitted"]
        rows[code] = dict(base, status="fitted", reasons="", seconds=round(time.time() - t0, 1),
                          **{f"n_fitted_{m}": int(nf[m]) for m in MODALITIES})
        print(f"[pyGAM] {dom.lineage}: fitted E/P/D {nf['E']}/{nf['P']}/{nf['D']} axes "
              f"in {time.time() - t0:.0f} s; wrote {path}")
    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(list(rows.values())), dataset, tool,
                TABLE_COLUMNS, codes=rows.keys() )
    return rows


if __name__ == "__main__":
    d = PygamConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None)
    p.add_argument("--tool", default=None, choices=TOOLS)
    p.add_argument("--output", default=OUTPUT)
    p.add_argument("--domain-run", default=None,
                   help="lineage domain run folder to fit (default: the only one there is)")
    p.add_argument("--n-genes", type=int, default=None,
                   help="fit only a random subset of this many genes (benchmarking)")
    p.add_argument("--n-splines", type=int, default=d.n_splines)
    p.add_argument("--objective", default=d.objective, choices=("GCV", "UBRE"))
    p.add_argument("--lam-min", type=float, default=d.lam_min)
    p.add_argument("--lam-max", type=float, default=d.lam_max)
    p.add_argument("--n-lam", type=int, default=d.n_lam)
    p.add_argument("--n-perm", type=int, default=d.n_perm)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--min-detect", type=float, default=d.min_detect,
                   help=f"axes below this weighted detection are not fitted (default: {d.min_detect})")
    p.add_argument("--n-grid", type=int, default=d.n_grid)
    p.add_argument("--n-jobs", type=int, default=d.n_jobs, help="parallel workers (joblib)")
    p.add_argument("--chunk", type=int, default=d.chunk, help="genes per parallel task")
    a = p.parse_args()

    cfg = dict(n_splines=a.n_splines, objective=a.objective, lam_min=a.lam_min,
               lam_max=a.lam_max, n_lam=a.n_lam, n_perm=a.n_perm, seed=a.seed,
               min_detect=a.min_detect, n_grid=a.n_grid, n_jobs=a.n_jobs, chunk=a.chunk)
    try:
        PygamConfig(**cfg)
    except ValueError as e:
        sys.exit(f"error: {e}")
    try:
        run(a.dataset, a.tool, output=a.output, n_genes=a.n_genes, domain_run=a.domain_run,
            **cfg)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
