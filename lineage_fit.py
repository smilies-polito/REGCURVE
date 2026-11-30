from __future__ import annotations

import argparse
import glob
import os
import sys
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import utils
from lineage import (OUTPUT, TOOLS, LineageDomain, domain_dir, fmt, resolve_domain_run,
                     write_config)

MODALITIES = ("E", "P", "D")
DEGREE = 3
ENGINE = "regcurve"
TABLE = "fit.tsv"                        # one per fit run folder
STATS = ("detect", "mean", "lam", "lam_edge", "edf", "rss", "rss0", "r2", "sigma2", "F")
TABLE_COLUMNS = ["code", "dataset", "tool", "lineage", "status", "reasons", "n_cells",
                 "max_tie_fraction", "min_mass_ratio", "cond_ratio", "K", "penalty_order",
                 "n_perm", "seed", "n_lambda", "min_basis_mass_ratio", "max_cond_ratio",
                 "s2_timestamp", "timestamp"]


@dataclass
class FitConfig:
    """Lineage Fit settings. K, q_lo and q_hi are not settings: they come from each lineage domain file.

    `max_cond_ratio` is None (condition guard off; the ratio is still recorded) until the tie
    sweep has calibrated it. `min_basis_mass_ratio = 0.5` is the primary support rule. The
    n_perm >= 1/alpha check lives in gene_labels.py, where alpha is set.
    """
    n_perm: int = 20
    n_lambda: int = 60
    penalty_order: int = 2
    min_basis_mass_ratio: float = 0.5
    max_cond_ratio: float | None = None
    seed: int = 0

    def __post_init__(self):
        if int(self.n_perm) < 1:
            raise ValueError(f"n_perm must be >= 1, got {self.n_perm}")
        if self.penalty_order not in (2, 3):
            raise ValueError(f"penalty_order must be 2 or 3, got {self.penalty_order}")
        if int(self.n_lambda) < 3:
            raise ValueError(f"n_lambda must be >= 3, got {self.n_lambda}")
        if not self.min_basis_mass_ratio > 0:
            raise ValueError(f"min_basis_mass_ratio must be > 0, got {self.min_basis_mass_ratio}")
        if self.max_cond_ratio is not None and not self.max_cond_ratio > 0:
            raise ValueError(f"max_cond_ratio must be > 0 or unset, got {self.max_cond_ratio}")

    def to_record(self) -> dict:
        """h5-serialisable values (an unset max_cond_ratio is stored as NaN)."""
        d = asdict(self)
        d["max_cond_ratio"] = np.nan if d["max_cond_ratio"] is None else float(d["max_cond_ratio"])
        return d


def draw_permutations(n: int, n_perm: int, seed: int, code: str) -> list:
    """The lineage's B permutations, seeded by (seed, crc32(code)); shared by genes and modalities."""
    rng = np.random.default_rng([int(seed), zlib.crc32(str(code).encode())])
    return [rng.permutation(n) for _ in range(int(n_perm))]


def write_table(path: str, rows: pd.DataFrame, dataset: str, tool: str, columns: list,
                codes=None) -> pd.DataFrame:
    """Replace the rows of (dataset, tool) -- only those of `codes` if given -- with `rows`.

    The whole file is rewritten with one schema, `columns`: columns that are no longer in the
    schema are dropped, missing ones are left empty. Written to a temporary file then renamed.
    """
    rows = rows.reindex(columns=columns)
    if os.path.exists(path):
        old = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        drop = (old["dataset"] == dataset) & (old["tool"] == tool)
        if codes is not None:
            drop &= old["code"].isin(list(codes))
        old = old.loc[~drop].reindex(columns=columns, fill_value="")
        table = pd.concat([old, rows.astype(object)], ignore_index=True)
    else:
        table = rows
    tmp = f"{path}.tmp"
    table.to_csv(tmp, sep="\t", index=False, na_rep="")
    os.replace(tmp, path)
    return table


def remove(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


class BasisSupportError(Exception):
    """The cells do not support every basis function (or G is not positive definite)."""

    def __init__(self, reason: str, info: dict):
        super().__init__(reason)
        self.reason = reason
        self.info = info


class LineageBasis:
    """Everything shared by the genes and modalities of one lineage.

    Knots, the sparse basis B (n x K) and B o w, G = B'WB, the O'Sullivan penalty P, the
    support check, the Demmler-Reinsch decomposition and the REML lambda grid.
    `check_support=False` (tie sweep only) skips the threshold rules; a failing Cholesky still
    raises BasisSupportError.
    """

    def __init__(self, u, w, K, order=2, n_lambda=60, min_basis_mass_ratio=0.5,
                 max_cond_ratio=None, check_support=True):
        self.u = np.asarray(u, dtype=np.float64)
        self.w = np.asarray(w, dtype=np.float64)
        self.n = int(self.u.size)
        self.sw = float(self.w.sum())
        self.K, self.order, self.degree = int(K), int(order), DEGREE
        self.knots = utils.bspline_knots(self.K, DEGREE)
        self.B = utils.bspline_basis(self.u, self.knots, DEGREE)               # sparse n x K
        self.BW = sparse.csr_matrix(sparse.diags(self.w) @ self.B)             # sparse n x K
        self.G = np.asarray((self.BW.T @ self.B).toarray(), dtype=np.float64)  # K x K
        self.P = utils.osullivan_penalty(self.knots, DEGREE, self.order)
        sup = utils.basis_support_check(self.G, self.B, self.w, self.knots, DEGREE,
                                        min_basis_mass_ratio, max_cond_ratio)
        self.support = dict(max_tie_fraction=utils.max_tie_fraction(self.u, self.w),
                            min_mass_ratio=sup["mass_ratio_min"], worst_basis=sup["worst_basis"],
                            cond_ratio=sup["cond_ratio"])
        if check_support and not sup["ok"]:
            raise BasisSupportError(self._reason(sup["failed"], min_basis_mass_ratio,
                                                 max_cond_ratio), dict(self.support))
        try:
            self.dr = utils.demmler_reinsch(self.G, self.P, self.order)
        except np.linalg.LinAlgError:
            raise BasisSupportError(
                f"basis support: Cholesky of the Gram matrix failed (G not positive definite); "
                f"min basis mass ratio {self.support['min_mass_ratio']:.3g} "
                f"(basis {self.support['worst_basis']}), condition ratio "
                f"{self.support['cond_ratio']:.3g}; largest tied weight fraction "
                f"{self.support['max_tie_fraction']:.3f}", dict(self.support)) from None
        self.grid = utils.reml_lambda_grid(self.dr["eigvals"], self.order, n_lambda)

    def _reason(self, failed, min_mass, max_cond) -> str:
        s = self.support
        parts = []
        if "basis mass" in failed:
            parts.append(f"basis mass check: min basis mass ratio {s['min_mass_ratio']:.3g} "
                         f"< threshold {min_mass:g} (basis {s['worst_basis']})")
        if "Gram condition" in failed:
            parts.append(f"Gram condition check: condition ratio {s['cond_ratio']:.3g} "
                         f"> threshold {max_cond:g}")
        return (f"basis support: " + "; ".join(parts)
                + f"; largest tied weight fraction {s['max_tie_fraction']:.3f}")

    def solve(self, R, yy):
        """REML fit of all genes from their sufficient statistics R (K x G) and yy (G)."""
        dr = self.dr
        Z = utils.dr_rotate(dr["Linv"], dr["U"], R)
        fit = utils.reml_fit(Z, yy, dr["eigvals"], self.grid, self.n, self.order)
        fit["beta"] = utils.dr_coefficients(dr["Linv"], dr["U"], fit["Zs"])
        return fit


def _f_stat(basis: LineageBasis, st: dict):
    """Constant fit, REML spline fit and F-ratio from sufficient statistics."""
    rss0 = np.maximum(st["yy"] - st["s"] ** 2 / basis.sw, 0.0)
    fit = basis.solve(st["R"], st["yy"])
    return rss0, fit, utils.f_ratio(rss0, fit["rss"], fit["edf"], basis.n)


def fit_modality(basis: LineageBasis, Y, rows, perms) -> dict:
    """One modality of one lineage: every gene fitted, and its F under each permutation.

    Y: cells x genes (sparse or dense), `rows` the lineage's cells in Y, aligned with basis.u.
    Returns per-gene arrays (STATS), the coefficients `beta` (K x G) and `F_null` (G x B).
    """
    n, sw = basis.n, basis.sw
    Yl = utils.row_slice(Y, rows)
    st = utils.weighted_sufficient_stats(Yl, None, basis.BW, basis.w, detect=True)
    rss0, fit, F = _f_stat(basis, st)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(rss0 > 0, 1.0 - fit["rss"] / rss0, np.nan)
        sigma2 = fit["rss"] / (n - fit["edf"])
    F_null = np.empty((F.size, len(perms)))
    for b, perm in enumerate(perms):
        stp = utils.weighted_sufficient_stats(Yl, None, basis.BW[perm], basis.w[perm],
                                              detect=False)
        F_null[:, b] = _f_stat(basis, stp)[2]
    return dict(detect=st["det"] / sw, mean=st["s"] / sw, lam=fit["lam"], lam_edge=fit["edge"],
                edf=fit["edf"], rss=fit["rss"], rss0=rss0, r2=r2, sigma2=sigma2, F=F,
                beta=fit["beta"], F_null=F_null)


@dataclass
class LineageFit:
    """Fit result of one lineage: per-gene statistics, coefficients and permutation nulls."""
    lineage: str
    code: str
    genes: pd.Index
    K: int
    order: int
    knots: np.ndarray
    lambda_grid: np.ndarray
    q_lo: float
    q_hi: float
    N: float
    n: int
    cfg: FitConfig
    stats: dict                      # modality -> {stat: (G,) array}
    coef: np.ndarray                 # (G, 3, K)
    F_null: dict                     # modality -> (G, B)
    has_link: np.ndarray             # (G,) bool
    support: dict
    ids: dict = field(default_factory=dict)     # dataset, tool, s2_timestamp
    timestamp: str = ""

    def table(self) -> pd.DataFrame:
        cols = {f"{s}_{m}": self.stats[m][s] for m in MODALITIES for s in STATS}
        t = pd.DataFrame(cols, index=pd.Index(self.genes, name=None).astype(str))
        t["has_enhancer_link"] = np.asarray(self.has_link, dtype=bool)
        return t

    def anndata(self) -> ad.AnnData:
        """obs = every gene; X = (G, 3K) coefficients E_b00 .. D_b<K-1>; obsm F_null_<m> (G, B)."""
        G, K = len(self.genes), self.K
        var = pd.DataFrame(dict(modality=np.repeat(MODALITIES, K), basis=np.tile(np.arange(K), 3)),
                           index=[f"{m}_b{k:02d}" for m in MODALITIES for k in range(K)])
        a = ad.AnnData(X=self.coef.reshape(G, 3 * K).astype(np.float64), obs=self.table(), var=var)
        for m in MODALITIES:
            a.obsm[f"F_null_{m}"] = np.asarray(self.F_null[m], dtype=np.float64)
        a.uns["lineage_fit"] = dict(
            code=self.code, dataset=self.ids.get("dataset", ""), tool=self.ids.get("tool", ""),
            lineage=self.lineage, s2_timestamp=self.ids.get("s2_timestamp", ""),
            timestamp=self.timestamp, knots=np.asarray(self.knots), degree=DEGREE, K=int(K),
            penalty_order=int(self.order), lambda_grid=np.asarray(self.lambda_grid),
            N=float(self.N), n=int(self.n), q_lo=self.q_lo, q_hi=self.q_hi,
            n_perm=int(self.cfg.n_perm), modalities=list(MODALITIES), config=self.cfg.to_record(),
            support={k: float(v) for k, v in self.support.items()})
        return a


def fit_lineage(mats: dict, genes, domain: LineageDomain, N: float, has_link, code: str,
                cfg: FitConfig, ids: dict | None = None, timestamp: str = "") -> LineageFit:
    """Fit for one adequate lineage. K, q_lo, q_hi come from the lineage domain's parameters.

    mats: {"E", "P", "D"} -> cells x genes (shared gene index `genes`, all MuData cells).
    Raises BasisSupportError when the cells do not support the basis.
    """
    genes = pd.Index(genes).astype(str)
    rows = domain.rows # cells
    K = int(domain.params["n_basis"])
    u, w = domain.u[rows], domain.weights[rows] * float(N)
    basis = LineageBasis(u, w, K, cfg.penalty_order, cfg.n_lambda, cfg.min_basis_mass_ratio,
                         cfg.max_cond_ratio)
    perms = draw_permutations(basis.n, cfg.n_perm, cfg.seed, code)
    stats, F_null, coef = {}, {}, np.empty((len(genes), len(MODALITIES), K))
    for j, m in enumerate(MODALITIES):
        res = fit_modality(basis, mats[m], rows, perms)
        coef[:, j, :] = res.pop("beta").T
        F_null[m] = res.pop("F_null")
        stats[m] = res
    return LineageFit(lineage=domain.lineage, code=code, genes=genes, K=K, order=cfg.penalty_order,
                      knots=basis.knots, lambda_grid=basis.grid,
                      q_lo=float(domain.params["q_lo"]), q_hi=float(domain.params["q_hi"]),
                      N=float(N), n=basis.n, cfg=cfg, stats=stats, coef=coef, F_null=F_null,
                      has_link=np.asarray(has_link, dtype=bool), support=dict(basis.support),
                      ids=dict(ids or {}), timestamp=timestamp)


def run_name(c: dict) -> str:
    """Name of a regcurve fit run, e.g. perm1000_nlam60_pen2_mass0.5_cond-none_seed0."""
    return (f"perm{fmt(c['n_perm'])}_nlam{fmt(c['n_lambda'])}_pen{fmt(c['penalty_order'])}"
            f"_mass{fmt(c['min_basis_mass_ratio'])}_cond{fmt(c['max_cond_ratio'])}"
            f"_seed{fmt(c['seed'])}")


def fit_dir(output: str, dataset: str, domain_run: str, fit_run: str) -> str:
    """Folder of a fit run; fit_run is `<engine>/<name>` (any engine)."""
    return os.path.join(output, dataset, "lineage_fit", domain_run, fit_run)


def fit_path(output: str, dataset: str, domain_run: str, fit_run: str, code: str) -> str:
    return os.path.join(fit_dir(output, dataset, domain_run, fit_run), f"{code}.h5ad")

def _row(code, dataset, tool, lineage, status, reasons, n_cells, K, cfg, s2_ts, timestamp,
         support=None) -> dict:
    support = support or {}
    row = {c: np.nan for c in TABLE_COLUMNS}
    row.update(code=code, dataset=dataset, tool=tool, lineage=lineage, status=status,
               reasons="; ".join(reasons), n_cells=int(n_cells), K=int(K),
               penalty_order=cfg.penalty_order, n_perm=cfg.n_perm, seed=cfg.seed,
               n_lambda=cfg.n_lambda, min_basis_mass_ratio=cfg.min_basis_mass_ratio,
               max_cond_ratio=cfg.to_record()["max_cond_ratio"], s2_timestamp=s2_ts,
               timestamp=timestamp)
    for k in ("max_tie_fraction", "min_mass_ratio", "cond_ratio"):
        if k in support:
            row[k] = float(support[k])
    return row


def _lineage_files(output: str, dataset: str, tool: str, domain_run: str) -> list:
    folder = domain_dir(output, dataset, domain_run)
    files = sorted(glob.glob(os.path.join(folder, f"{dataset}-{tool}-*.h5ad")))
    if not files:
        raise FileNotFoundError(f"no lineage domain file in {folder} for {dataset}/{tool} --- run "
                                f"python lineage.py --dataset {dataset} --tool {tool} with these "
                                f"settings first")
    return files


def _mudata_path(output: str, dataset: str, tool: str) -> str:
    return os.path.join(output, dataset, f"greta_input_{tool}.h5mu")


def run(dataset: str, tool: str, output: str = OUTPUT, domain_run: str | None = None,
        **cfg) -> dict:
    """Fit every lineage of a domain run (default: the only one there is).

    Writes output/<dataset>/lineage_fit/<domain run>/regcurve/<fit run>/<code>.h5ad, config.json
    and the run's fit.tsv; the fit run is named after the settings (run_name).
    Raises before writing anything on invalid configuration, missing
    inputs, or cell names that differ between the MuData and a lineage-domain file.
    """
    import mudata as md

    config = FitConfig(**cfg)
    if tool not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, got {tool!r}")
    domain_run = resolve_domain_run(output, dataset, domain_run)
    fit_run = f"{ENGINE}/{run_name(asdict(config))}"
    out_dir = fit_dir(output, dataset, domain_run, fit_run)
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
    write_config(out_dir, stage="lineage_fit", engine=ENGINE, run=fit_run, dataset=dataset,
                      domain_run=domain_run, config=asdict(config))

    rows = {}
    for dom, ids in loaded:
        code = ids["code"]
        K = int(dom.params["n_basis"])
        path = fit_path(output, dataset, domain_run, fit_run, code)
        r = dom.rows
        meta = dict(dataset=dataset, tool=tool, s2_timestamp=ids["timestamp"])
        if not dom.adequate:
            reasons = ["lineage domain inadequate: " + "; ".join(dom.metrics["reasons"])]
            # tie is the highest quota of lineage mass along u
            tie = dict(max_tie_fraction=utils.max_tie_fraction(dom.u[r], dom.weights[r]))
            rows[code] = _row(code, dataset, tool, dom.lineage, "skipped", reasons, r.size, K,
                              config, ids["timestamp"], timestamp, tie)
            remove(path)
            print(f"{dom.lineage}: skipped ({reasons[0]})")
            continue
        try:
            fit = fit_lineage(mats, genes, dom, N, has_link, code, config, meta, timestamp)
        except BasisSupportError as e:
            rows[code] = _row(code, dataset, tool, dom.lineage, "skipped", [e.reason], r.size, K,
                              config, ids["timestamp"], timestamp, e.info)
            remove(path)
            print(f"{dom.lineage}: skipped ({e.reason})")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fit.anndata().write_h5ad(path, compression="gzip")
        rows[code] = _row(code, dataset, tool, dom.lineage, "fitted", [], fit.n, K, config,
                          ids["timestamp"], timestamp, fit.support)
        edges = {m: int(fit.stats[m]["lam_edge"].sum()) for m in MODALITIES}
        print(f"{dom.lineage}: K {K}, n {fit.n}, {len(genes)} genes, "
              f"lambda at grid edge E/P/D {edges['E']}/{edges['P']}/{edges['D']}; wrote {path}")

    table = os.path.join(out_dir, TABLE)
    write_table(table, pd.DataFrame(list(rows.values())), dataset, tool, TABLE_COLUMNS,
                codes=rows.keys())
    return rows



if __name__ == "__main__":
    p = argparse.ArgumentParser()
    d = FitConfig()
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--tool", type=str, default=None, choices=TOOLS)
    p.add_argument("--output", type=str, default=OUTPUT)
    p.add_argument("--domain-run", type=str, default=None,
                   help="lineage domain run folder to fit (default: the only one there is)")
    p.add_argument("--n-perm", type=int, default=d.n_perm,
                   help=f"permutations B (default: {d.n_perm})")
    p.add_argument("--n-lambda", type=int, default=d.n_lambda,
                   help=f"log-spaced lambda values for REML (default: {d.n_lambda})")
    p.add_argument("--penalty-order", type=int, default=d.penalty_order, choices=(2, 3),
                   help=f"derivative order of the O'Sullivan penalty (default: {d.penalty_order})")
    p.add_argument("--min-basis-mass-ratio", type=float, default=d.min_basis_mass_ratio,
                   help="minimum weight under each basis function, relative to u uniform "
                        f"(default: {d.min_basis_mass_ratio})")
    p.add_argument("--max-cond-ratio", type=float, default=d.max_cond_ratio,
                   help="maximum condition number of G relative to u uniform "
                        "(default: unset, guard off until calibrated)")
    p.add_argument("--seed", type=int, default=d.seed,
                   help=f"seed of the permutations (default: {d.seed})")
    a = p.parse_args()

    cfg = dict(n_perm=a.n_perm, n_lambda=a.n_lambda, penalty_order=a.penalty_order,
               min_basis_mass_ratio=a.min_basis_mass_ratio, max_cond_ratio=a.max_cond_ratio,
               seed=a.seed)
    try:
        run(a.dataset, a.tool, output=a.output, domain_run=a.domain_run, **cfg)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
