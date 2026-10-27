"""
Stateless helpers shared by the GRETA modules (arrays in, arrays out).

Lineage domain (S2)
    weighted_ecdf, lineage_cells, normalize_weights, effective_sample_size,
    retained_mass, support_in_tau, lineage_adequacy, lineage_metrics
Splines
    bspline_knots, bspline_basis, difference_penalty
Statistics
    bh
Curves
    u_grid, resample, srvf, warp_srvf, l2_curve_norm, first_crossing, pooled_scale
Data access
    membership_matrix, modality_matrices, row_chunks

Nothing in this module densifies a cells x genes matrix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import BSpline


# =========================================================================== S2
def weighted_ecdf(tau, w=None) -> np.ndarray:
    """Mid-point weighted ECDF of `tau`; tied values share one u.

    u_c = ( sum_{tau_c' < tau_c} w_c' + 1/2 sum_{tau_c' = tau_c} w_c' ) / sum w

    Depends on `tau` only through its order: any strictly increasing transform
    of `tau` returns the same u. With `w=None` all cells weigh the same.
    """
    tau = np.asarray(tau, dtype=np.float64)
    if tau.ndim != 1:
        raise ValueError(f"tau must be one-dimensional, got shape {tau.shape}")
    if not np.all(np.isfinite(tau)):
        raise ValueError(f"tau has {np.sum(~np.isfinite(tau))} non-finite values")
    w = np.ones_like(tau) if w is None else np.asarray(w, dtype=np.float64)
    if w.shape != tau.shape:
        raise ValueError(f"w has shape {w.shape}, tau has shape {tau.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite and non-negative")
    total = w.sum()
    if total <= 0:
        raise ValueError("weights sum to zero")

    order = np.argsort(tau, kind="mergesort")
    _, inv = np.unique(tau[order], return_inverse=True)
    mass = np.bincount(inv, weights=w[order])          # weight per distinct tau
    below = np.cumsum(mass) - mass                     # weight strictly below
    u = np.empty_like(tau)
    u[order] = ((below + 0.5 * mass) / total)[inv]
    return u


def _lineage_index(lineage, names) -> int:
    if isinstance(lineage, (int, np.integer)):
        return int(lineage)
    names = list(names)
    if lineage not in names:
        raise KeyError(f"lineage {lineage!r} not in {names}")
    return names.index(lineage)


def lineage_cells(W, lineage, alpha=0.1, names=None) -> np.ndarray:
    """Cells kept for a lineage: W[c,l] > 0 and W[c,l] >= alpha * max_k W[c,k].

    `lineage` is a column index, or a name looked up in `names`
    (or in `W.columns` when W is a DataFrame). alpha=0 disables selection.
    """
    if names is None and hasattr(W, "columns"):
        names = W.columns
    j = _lineage_index(lineage, names if names is not None else []) 
    W = np.asarray(W, dtype=np.float64)
    w = W[:, j]
    return (w > 0) & (w >= alpha * W.max(axis=1))


def normalize_weights(w, cells) -> np.ndarray:
    """w~_c = w_c / sum_{C} w for c in `cells`, 0 elsewhere."""
    w = np.asarray(w, dtype=np.float64)
    out = np.where(cells, w, 0.0)
    total = out.sum()
    if total <= 0:
        raise ValueError("selected cells carry zero weight")
    return out / total


def effective_sample_size(w) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=np.float64)
    s2 = np.sum(w ** 2)
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def retained_mass(w, cells) -> float:
    """Fraction of a lineage's raw weight kept by the cell selection."""
    w = np.asarray(w, dtype=np.float64)
    total = w.sum()
    return float(w[cells].sum() / total) if total > 0 else 0.0


def support_in_tau(tau, u, q_lo=0.01, q_hi=0.99) -> tuple[float, float]:
    """Interval [a_l, b_l] in tau units matching [q_lo, q_hi] in u. Reporting only."""
    tau, u = np.asarray(tau, dtype=np.float64), np.asarray(u, dtype=np.float64)
    order = np.argsort(u, kind="mergesort")
    a, b = np.interp([q_lo, q_hi], u[order], tau[order])
    return float(a), float(b)


def lineage_adequacy(tau, w, n_basis, beta=10.0) -> dict:
    """Checks whether a lineage carries enough data to fit n_basis spline coefficients.

    Fails if the total weight is zero, if n_eff < beta * n_basis, or if fewer than
    n_basis distinct tau values carry weight. Returns the numbers and the failed reasons.
    """
    tau, w = np.asarray(tau, dtype=np.float64), np.asarray(w, dtype=np.float64)
    mass = float(w.sum())
    n_eff = effective_sample_size(w)
    n_distinct = int(np.unique(tau[w > 0]).size)
    reasons = []
    if mass <= 0:
        reasons.append("zero total weight")
    if n_eff < beta * n_basis:
        reasons.append(f"n_eff {n_eff:.1f} < {beta:g} x {n_basis} basis functions")
    if n_distinct < n_basis:
        reasons.append(f"{n_distinct} distinct tau values < {n_basis} basis functions")
    return dict(mass=mass, n_eff=n_eff, n_cells=int(np.sum(w > 0)),
                n_distinct_tau=n_distinct, ok=not reasons, reasons=reasons)


def lineage_metrics(tau, W, lineage_idx, cells, u, n_basis=10, beta=10.0,
                    q_lo=0.01, q_hi=0.99) -> dict:
    """All gene-independent S2 metrics of one lineage, ending in the adequacy verdict."""
    W = np.asarray(W, dtype=np.float64)
    w_raw = W[:, lineage_idx]
    w_sel = np.where(cells, w_raw, 0.0)
    adequacy = lineage_adequacy(tau, w_sel, n_basis, beta)
    a, b = support_in_tau(tau[cells], u[cells], q_lo, q_hi) if cells.any() else (np.nan, np.nan)
    return dict(
        n_cells=int(cells.sum()),
        mass=adequacy["mass"],
        n_eff=adequacy["n_eff"],
        retained_mass=retained_mass(w_raw, cells),
        n_distinct_tau=adequacy["n_distinct_tau"],
        support_tau=[a, b],
        adequate=adequacy["ok"],
        reasons=adequacy["reasons"],
    )


# ======================================================================= splines
def bspline_knots(n_basis: int, degree: int = 3, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Clamped, uniformly spaced knot vector giving `n_basis` B-splines on [lo, hi]."""
    inner = np.linspace(lo, hi, n_basis - degree + 1)
    return np.concatenate([np.full(degree, lo), inner, np.full(degree, hi)])


def bspline_basis(x, knots, degree: int = 3) -> sparse.csr_matrix:
    """Sparse B-spline design matrix (len(x) x n_basis); x is clipped to the knot range."""
    x = np.clip(np.asarray(x, dtype=np.float64), knots[degree], knots[-degree - 1])
    return sparse.csr_matrix(BSpline.design_matrix(x, knots, degree))


def difference_penalty(n_basis: int, order: int = 2) -> np.ndarray:
    """P = D'D with D the `order`-th difference operator (Eilers & Marx)."""
    D = np.diff(np.eye(n_basis), n=order, axis=0)
    return D.T @ D


# ==================================================================== statistics
def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


# ======================================================================== curves
def u_grid(q_lo=0.01, q_hi=0.99, n_points=100) -> np.ndarray:
    """Evenly spaced points in [q_lo, q_hi] of u, where portraits are evaluated."""
    if not 0.0 <= q_lo < q_hi <= 1.0:
        raise ValueError(f"need 0 <= q_lo < q_hi <= 1, got {q_lo}, {q_hi}")
    return np.linspace(q_lo, q_hi, n_points)


def resample(curves, n_points: int) -> np.ndarray:
    """Linear resampling of (..., P, M) curves on a uniform grid to n_points."""
    curves = np.asarray(curves, dtype=np.float64)
    P = curves.shape[-2]
    if P == n_points:
        return curves
    src, dst = np.linspace(0, 1, P), np.linspace(0, 1, n_points)
    idx = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, P - 2)
    frac = ((dst - src[idx]) / (src[idx + 1] - src[idx]))[:, None]
    return curves[..., idx, :] * (1 - frac) + curves[..., idx + 1, :] * frac


def srvf(curves) -> np.ndarray:
    """Square-root velocity q = c' / sqrt(|c'|) of (..., P, M) curves on t in [0, 1].

    The parameter domain is taken as [0, 1] whatever the u-range of the grid: an
    affine change of parameter is itself a reparameterization. q = 0 where c' = 0.
    """
    curves = np.asarray(curves, dtype=np.float64)
    t = np.linspace(0.0, 1.0, curves.shape[-2])
    v = np.gradient(curves, t, axis=-2)
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(speed > 1e-12, v / np.sqrt(speed), 0.0)
    return q


def warp_srvf(q, gamma) -> np.ndarray:
    """Group action (q o gamma) sqrt(gamma') for q of shape (P, M) and gamma on [0, 1]."""
    t = np.linspace(0.0, 1.0, q.shape[0])
    gdot = np.maximum(np.gradient(gamma, t), 0.0)
    qg = np.stack([np.interp(gamma, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    return qg * np.sqrt(gdot)[:, None]


def l2_curve_norm(diff) -> float:
    """sqrt( int_0^1 |diff(t)|^2 dt ) for diff of shape (P, M), trapezoidal rule."""
    t = np.linspace(0.0, 1.0, diff.shape[0])
    return float(np.sqrt(np.trapezoid(np.sum(diff ** 2, axis=1), t)))


def first_crossing(u, y, level) -> float:
    """First u at which y reaches `level`, by linear interpolation; NaN if never.

    y is assumed to start below `level` (callers pass the curve rescaled so that
    it runs from 0 at its start towards 1 at its extreme).
    """
    u, y = np.asarray(u, dtype=np.float64), np.asarray(y, dtype=np.float64)
    hit = np.flatnonzero(y >= level)
    if hit.size == 0:
        return np.nan
    i = hit[0]
    if i == 0:
        return float(u[0])
    y0, y1 = y[i - 1], y[i]
    frac = (level - y0) / (y1 - y0) if y1 != y0 else 0.0
    return float(u[i - 1] + frac * (u[i] - u[i - 1]))


def pooled_scale(curves) -> np.ndarray:
    """Per-modality scale of (G, P, M) curves: within-gene deviation pooled over genes and grid.

    sqrt( mean_{g,t} (f_g(t) - mean_t f_g)^2 ) per modality. Using deviations from
    each gene's own mean measures the dynamic range of the modality, not the
    spread of baselines between genes.
    """
    curves = np.asarray(curves, dtype=np.float64)
    dev = curves - curves.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(dev ** 2, axis=(0, 1)))
    return np.where(scale > 0, scale, 1.0)


# =================================================================== data access
def membership_matrix(mdata, key="membership") -> tuple[np.ndarray, list[str]]:
    """Membership matrix W (cells x lineages) and the lineage names, in uns['lineages'] order."""
    M = mdata.obsm[key]
    names = [str(x) for x in mdata.uns.get("lineages", [])]
    if hasattr(M, "columns"):
        cols = [str(c) for c in M.columns]
        names = names or cols
        missing = [n for n in names if n not in cols]
        if missing:
            raise KeyError(f"lineages {missing} not in obsm[{key!r}] columns {cols}")
        return np.asarray(M[names], dtype=np.float64), names
    if not names:
        raise KeyError("obsm membership has no column names and uns['lineages'] is empty")
    return np.asarray(M, dtype=np.float64), names


def modality_matrices(mdata, mapping=None) -> tuple[dict, pd.Index]:
    """Signal matrices (cells x genes) per GRETA modality, on one shared gene index.

    mapping: GRETA modality -> MuData modality, default {"E": "R", "P": "P", "D": "D"}.
    Sparse matrices are returned as CSR. Column selection happens only when the
    modalities do not already share the same var_names order.
    """
    mapping = mapping or {"E": "R", "P": "P", "D": "D"}
    var = {m: pd.Index(mdata.mod[k].var_names.astype(str)) for m, k in mapping.items()}
    first = next(iter(var.values()))
    if all(v.equals(first) for v in var.values()):
        genes = first
    else:
        common = set(first)
        for v in var.values():
            common &= set(v)
        genes = pd.Index(sorted(common))
    out = {}
    for m, k in mapping.items():
        X = mdata.mod[k].X
        if not var[m].equals(genes):
            X = X[:, var[m].get_indexer(genes)]
        out[m] = X.tocsr() if sparse.issparse(X) else np.asarray(X)
    return out, genes


def row_chunks(rows, n_cols, row_chunk=20000, dense=False, max_dense_values=5e7):
    """Split row indices into blocks; dense inputs get smaller blocks to bound memory."""
    rows = np.asarray(rows)
    size = row_chunk
    if dense:
        size = max(1, min(row_chunk, int(max_dense_values // max(n_cols, 1))))
    for s in range(0, len(rows), size):
        yield s, rows[s:s + size]


def mod_key(lineage: str) -> str:
    """MuData modality key for a lineage name ('/' is not allowed in h5 paths)."""
    return str(lineage).replace("/", "_")


# ================================================================ Fréchet (numba)
_FRECHET_KERNELS = None


def _frechet_kernels():
    """Compile the discrete Fréchet kernels once per process (numba is imported lazily)."""
    global _FRECHET_KERNELS
    if _FRECHET_KERNELS is None:
        import numba

        @numba.njit
        def one(a, b):
            n, m = a.shape[0], b.shape[0]
            C = np.empty((n, m))
            for i in range(n):
                for j in range(m):
                    d = np.sqrt(np.sum((a[i] - b[j]) ** 2))
                    if i == 0 and j == 0:
                        C[i, j] = d
                    elif i == 0:
                        C[i, j] = max(C[i, j - 1], d)
                    elif j == 0:
                        C[i, j] = max(C[i - 1, j], d)
                    else:
                        C[i, j] = max(min(C[i - 1, j], C[i - 1, j - 1], C[i, j - 1]), d)
            return C[n - 1, m - 1]

        @numba.njit(parallel=True)
        def pairs(R, iu, ju, out):
            for k in numba.prange(iu.shape[0]):
                out[k] = one(R[iu[k]], R[ju[k]])

        _FRECHET_KERNELS = (one, pairs)
    return _FRECHET_KERNELS


def discrete_frechet(a, b) -> float:
    """Discrete Fréchet distance between two curves of shape (P, M) (Eiter & Mannila 1994)."""
    one, _ = _frechet_kernels()
    return float(one(np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)))


def frechet_matrix(R, n_jobs: int = 1) -> np.ndarray:
    """(G, G) discrete Fréchet distances between curves R of shape (G, P, M); numba threads = n_jobs."""
    import numba
    _, pairs = _frechet_kernels()
    R = np.ascontiguousarray(R, dtype=np.float64)
    G = R.shape[0]
    iu, ju = np.triu_indices(G, k=1)
    out = np.empty(len(iu))
    threads = numba.config.NUMBA_NUM_THREADS if n_jobs is None or n_jobs < 1 else min(n_jobs, numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(threads)
    pairs(R, iu.astype(np.int64), ju.astype(np.int64), out)
    D = np.zeros((G, G))
    D[iu, ju] = out
    D[ju, iu] = out
    return D
