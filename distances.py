"""
S5 -- distances between the portraits of one portrait run.

    l2        sqrt( mean over the u-grid of |x_i(u) - x_j(u)|^2 ): keeps timing; Euclidean, so Ward
              and PCA apply. On portraits centred on their mean and scaled to unit RMS it equals
              sqrt(2 (1 - r)), r the correlation of the two stacked curves.
    elastic   square-root velocity + optimal warp (fdasrsf DP); ignores translation and
              reparameterization (pace along the lineage); a metric
    dtw       dynamic time warping on positions (tslearn), Sakoe-Chiba band; ignores pace but its
              warps may stall; NOT a metric
    frechet   discrete Frechet on positions (numba); ignores pace; decided by the worst point

Normalization is done by portraits.py and recorded in each portrait file. A distance that ignores
pace is refused on portraits whose centre or size scale depends on timing (mean, rms): that
would put timing back in through the normalization. --force overrides.

fdasrsf (pinned 2.7.2): `fdasrsf.curve_functions.optimum_reparam_curve(q1, q2)` returns the warp
aligning q2 to q1 for curves in R^n (arrays n x T) by dynamic programming; no rotation and no
scale alignment (GRETA's axes are named). Cost: ~2.6 ms per pair at 50 points, ~12 ms at 100,
so the warping distances run on portraits resampled to n_points.

Outputs: <output>/<dataset>/distances/<...>/<portrait run>/<distance run>/
    <set>.npz (D float32, genes), distances.tsv, config.json

    python distances.py --dataset share_seq --tool palantir --distance l2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import runs
import utils
from lineage import fmt, write_config
from lineage_fit import write_table
from portraits import TIMING_FREE_CENTRES, TIMING_FREE_SCALES, load_set

STAGE = "distances"
TABLE = "distances.tsv"
TABLE_COLUMNS = ["code", "set", "dataset", "tool", "dim", "n_genes", "seconds", "median_distance",
                 "timestamp"]


# ==================================================================== distances
class PortraitDistance(ABC):
    name: str = "distance"
    invariances: frozenset = frozenset()
    is_metric: bool = True
    is_euclidean: bool = False
    over_quotient: bool = False     # True when its warps form a larger set than reparameterizations

    @abstractmethod
    def prepare(self, X) -> np.ndarray:
        """(G, P, M) portraits -> per-portrait representation, computed once."""

    @abstractmethod
    def matrix(self, X, n_jobs=None) -> np.ndarray:
        """(G, G) symmetric distance matrix with zero diagonal."""

    def describe(self) -> dict:
        return dict(name=self.name, invariances=sorted(self.invariances), is_metric=self.is_metric,
                    is_euclidean=self.is_euclidean, over_quotient=self.over_quotient)


class L2Distance(PortraitDistance):
    """sqrt( mean_u |x_i(u) - x_j(u)|^2 ) on the portraits' own u-grid (no resampling)."""
    name = "l2"
    invariances = frozenset()
    is_metric = True
    is_euclidean = True

    def __init__(self, **_):
        pass

    def prepare(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X.reshape(X.shape[0], -1) / np.sqrt(X.shape[1])

    def matrix(self, X, n_jobs=None) -> np.ndarray:
        R = self.prepare(X)
        sq = np.sum(R ** 2, axis=1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * R @ R.T, 0.0))
        D = (D + D.T) / 2.0
        np.fill_diagonal(D, 0.0)
        return D


def _elastic_pairs(Q, pairs, symmetrize):
    import fdasrsf.curve_functions as cf
    out = np.empty(len(pairs))
    for k, (i, j) in enumerate(pairs):
        out[k] = _elastic_one(cf, Q[i], Q[j])
        if symmetrize:
            out[k] = 0.5 * (out[k] + _elastic_one(cf, Q[j], Q[i]))
    return out


def _elastic_one(cf, qi, qj) -> float:
    """|| q_i - (q_j o gamma*) sqrt(gamma*') ||, gamma* aligning q_j to q_i. q of shape (T, M)."""
    gam = cf.optimum_reparam_curve(np.ascontiguousarray(qi.T), np.ascontiguousarray(qj.T))
    return utils.l2_curve_norm(qi - utils.warp_srvf(qj, gam))


class ElasticDistance(PortraitDistance):
    """Elastic (SRVF) distance with optimal reparameterization; rotation and scale alignment OFF."""
    name = "elastic"
    invariances = frozenset({"translation", "reparameterization"})

    def __init__(self, n_points: int = 50, symmetrize: bool = True, n_jobs: int = 1,
                 verbose: bool = True, **_):
        self.n_points, self.symmetrize, self.n_jobs, self.verbose = n_points, symmetrize, n_jobs, verbose

    def prepare(self, X) -> np.ndarray:
        return utils.srvf(utils.resample(X, self.n_points))

    def align(self, X_i, X_j) -> np.ndarray:
        """Optimal warp gamma* on [0, 1] (n_points) such that X_j o gamma* best matches X_i."""
        import fdasrsf.curve_functions as cf
        qi, qj = self.prepare(np.stack([X_i, X_j]))
        return cf.optimum_reparam_curve(np.ascontiguousarray(qi.T), np.ascontiguousarray(qj.T))

    def matrix(self, X, n_jobs=None) -> np.ndarray:
        n_jobs = self.n_jobs if n_jobs is None else n_jobs
        Q = self.prepare(X)
        G = Q.shape[0]
        iu, ju = np.triu_indices(G, k=1)
        pairs = np.stack([iu, ju], axis=1)
        vals = np.empty(len(pairs))
        n_probe = min(100, len(pairs))
        t0 = time.time()
        vals[:n_probe] = _elastic_pairs(Q, pairs[:n_probe], self.symmetrize)
        if self.verbose and n_probe:
            per = (time.time() - t0) / n_probe
            eta = per * (len(pairs) - n_probe) / max(n_jobs if n_jobs > 0 else 1, 1)
            print(f"  elastic: {len(pairs)} pairs, ~{per * 1e3:.1f} ms/pair, "
                  f"estimated {eta / 60:.1f} min on {n_jobs} job(s)")
        rest = pairs[n_probe:]
        if len(rest):
            n_chunks = max(1, min(len(rest), 8 * max(n_jobs if n_jobs > 0 else 8, 1)))
            out = Parallel(n_jobs=n_jobs)(delayed(_elastic_pairs)(Q, c, self.symmetrize)
                                          for c in np.array_split(rest, n_chunks))
            vals[n_probe:] = np.concatenate(out)
        D = np.zeros((G, G))
        D[iu, ju] = vals
        D[ju, iu] = vals
        return D

    def describe(self) -> dict:
        return dict(super().describe(), n_points=self.n_points, symmetrize=self.symmetrize)


class DTWDistance(PortraitDistance):
    """Multivariate DTW on positions (tslearn), Sakoe-Chiba band of radius round(window * n_points).
    Not a metric, and its warps may be stationary: it can merge genuinely different curves."""
    name = "dtw"
    invariances = frozenset({"reparameterization"})
    is_metric = False
    over_quotient = True

    def __init__(self, n_points: int = 50, window: float = 0.25, n_jobs: int = 1, **_):
        self.n_points, self.window, self.n_jobs = n_points, window, n_jobs

    @property
    def radius(self) -> int:
        return max(1, int(round(self.window * self.n_points)))

    def prepare(self, X) -> np.ndarray:
        return utils.resample(X, self.n_points)

    def matrix(self, X, n_jobs=None) -> np.ndarray:
        from tslearn.metrics import cdist_dtw
        n_jobs = self.n_jobs if n_jobs is None else n_jobs
        D = np.asarray(cdist_dtw(self.prepare(X), global_constraint="sakoe_chiba",
                                 sakoe_chiba_radius=self.radius, n_jobs=n_jobs), dtype=np.float64)
        D = (D + D.T) / 2.0
        np.fill_diagonal(D, 0.0)
        return D

    def describe(self) -> dict:
        return dict(super().describe(), n_points=self.n_points, window=self.window,
                    radius=self.radius)


class FrechetDistance(PortraitDistance):
    """Discrete Frechet distance on positions (numba). An L-infinity quantity: decided by the
    worst-matched point, often an endpoint, the least supported part of a fit."""
    name = "frechet"
    invariances = frozenset({"reparameterization"})

    def __init__(self, n_points: int = 50, n_jobs: int = 1, **_):
        self.n_points, self.n_jobs = n_points, n_jobs

    def prepare(self, X) -> np.ndarray:
        return utils.resample(X, self.n_points)

    def matrix(self, X, n_jobs=None) -> np.ndarray:
        n_jobs = self.n_jobs if n_jobs is None else n_jobs
        return utils.frechet_matrix(self.prepare(X), n_jobs=n_jobs)

    def describe(self) -> dict:
        return dict(super().describe(), n_points=self.n_points)


DISTANCES = {"l2": L2Distance, "elastic": ElasticDistance, "dtw": DTWDistance,
             "frechet": FrechetDistance}
WARPING = ("elastic", "dtw", "frechet")


def make_distance(name: str, **kw) -> PortraitDistance:
    if name not in DISTANCES:
        raise ValueError(f"unknown distance {name!r}; available: {list(DISTANCES)}")
    return DISTANCES[name](**kw)


def check_normalization(distance: str, norm: dict, force: bool = False) -> list:
    """Refuse a warping distance on portraits normalized with timing-dependent centre/scale."""
    centre, scale = norm["centre"], norm["scale"]
    notes = []
    if distance in WARPING:
        bad = []
        if scale not in TIMING_FREE_SCALES:
            bad.append(f"scale {scale!r}")
        if distance != "elastic" and centre not in TIMING_FREE_CENTRES:
            bad.append(f"centre {centre!r}")     # the SRVF ignores translation, so elastic is exempt
        if bad:
            msg = (f"{distance} ignores timing, but the portraits use {' and '.join(bad)}, which "
                   f"depend on when a gene changes: build portraits with --distance {distance}")
            if not force:
                raise ValueError(msg + " (or pass --force)")
            notes.append("forced: " + msg)
    elif (centre, scale) != ("mean", "rms"):
        notes.append(f"l2 on portraits with centre {centre!r} and scale {scale!r}: not the "
                     f"correlation distance")
    for n in notes:
        warnings.warn(n)
    return notes


# ============================================================================= run
@dataclass
class DistanceConfig:
    distance: str = "l2"
    n_points: int = 50          # warping distances only
    symmetrize: bool = True     # elastic only
    window: float = 0.25        # dtw only

    def __post_init__(self):
        if self.distance not in DISTANCES:
            raise ValueError(f"distance must be one of {list(DISTANCES)}, got {self.distance!r}")

    def settings(self) -> dict:
        """The settings that change the result for this distance."""
        d = dict(distance=self.distance)
        if self.distance in WARPING:
            d["n_points"] = int(self.n_points)
        if self.distance == "elastic":
            d["symmetrize"] = bool(self.symmetrize)
        if self.distance == "dtw":
            d["window"] = float(self.window)
        return d


def run_name(c: DistanceConfig) -> str:
    """e.g. l2, elastic_pts50_symtrue, dtw_pts50_win0.25, frechet_pts50."""
    s = c.settings()
    parts = [c.distance]
    if "n_points" in s:
        parts.append(f"pts{fmt(s['n_points'])}")
    if "symmetrize" in s:
        parts.append(f"sym{fmt(s['symmetrize'])}")
    if "window" in s:
        parts.append(f"win{fmt(s['window'])}")
    return "_".join(parts)


def load_distance(path: str) -> tuple[np.ndarray, pd.Index]:
    z = np.load(path, allow_pickle=False)
    return z["D"].astype(np.float64), pd.Index(z["genes"]).astype(str)


def run(dataset: str, tool: str, output: str, given: dict, lineages=None, n_jobs: int = 1,
        force: bool = False, **cfg) -> dict:
    config = DistanceConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "portrait_run", given)
    por_dir = runs.stage_dir(output, dataset, "portraits", chain)
    norm = runs.read_config(por_dir)["normalization"]
    notes = check_normalization(config.distance, norm, force)
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = runs.set_files(por_dir, dataset, tool, codes)
    if not files:
        raise FileNotFoundError(f"no portrait set in {por_dir} for {dataset}/{tool}")
    dist = make_distance(config.distance, n_points=config.n_points, symmetrize=config.symmetrize,
                         window=config.window, n_jobs=n_jobs)
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=config.settings(),
                 distance=dist.describe(), portrait_normalization=norm, notes=notes)
    timestamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for f in files:
        sid = os.path.basename(f)[:-len(".h5ad")]
        code, dim = runs.split_set(sid)
        s = load_set(f)
        t0 = time.time()
        D = dist.matrix(s["X"], n_jobs=n_jobs)
        sec = time.time() - t0
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, f"{sid}.npz"), D=D.astype(np.float32),
                            genes=np.asarray(s["genes"], dtype=str))
        iu = np.triu_indices(len(D), k=1)
        rows.append(dict(code=code, set=sid, dataset=dataset, tool=tool, dim=dim,
                         n_genes=len(D), seconds=round(sec, 2),
                         median_distance=float(np.median(D[iu])) if len(iu[0]) else np.nan,
                         timestamp=timestamp))
        print(f"{sid}: {config.distance} on {len(D)} genes in {sec:.1f} s")
    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(rows), dataset, tool, TABLE_COLUMNS,
                codes=None if codes is None else list(codes))
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, rows=rows)


if __name__ == "__main__":
    d = DistanceConfig()
    p = argparse.ArgumentParser(description="S5 distances between portraits")
    runs.add_common_args(p, "portrait_run")
    p.add_argument("--distance", default=d.distance, choices=list(DISTANCES))
    p.add_argument("--n-points", type=int, default=d.n_points,
                   help="resampled points for elastic / dtw / frechet")
    p.add_argument("--symmetrize", action=argparse.BooleanOptionalAction, default=d.symmetrize)
    p.add_argument("--window", type=float, default=d.window, help="dtw Sakoe-Chiba band")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--force", action="store_true",
                   help="allow a warping distance on timing-dependent normalization")
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, n_jobs=a.n_jobs,
            force=a.force, distance=a.distance, n_points=a.n_points, symmetrize=a.symmetrize,
            window=a.window)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
