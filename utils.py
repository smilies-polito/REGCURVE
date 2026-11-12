from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import BSpline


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


def bspline_knots(n_basis: int, degree: int = 3, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Clamped, uniformly spaced knot vector giving `n_basis` B-splines on [lo, hi]."""
    inner = np.linspace(lo, hi, n_basis - degree + 1)
    return np.concatenate([np.full(degree, lo), inner, np.full(degree, hi)])


def bspline_basis(x, knots, degree: int = 3) -> sparse.csr_matrix:
    """Sparse B-spline design matrix (len(x) x n_basis); x is clipped to the knot range."""
    x = np.clip(np.asarray(x, dtype=np.float64), knots[degree], knots[-degree - 1])
    return sparse.csr_matrix(BSpline.design_matrix(x, knots, degree))


def _interval_gram(knots, degree: int, deriv: int) -> np.ndarray:
    """int_{t_degree}^{t_K} B_j^(deriv)(u) B_k^(deriv)(u) du, exact.

    On each interval between distinct knots B^(deriv) is a polynomial of degree
    `degree - deriv`, so the integrand has degree 2 (degree - deriv) and
    Gauss-Legendre with `degree + 1 - deriv` nodes per interval integrates it exactly.
    """
    t = np.asarray(knots, dtype=np.float64)
    K = len(t) - degree - 1
    if not 0 <= deriv <= degree:
        raise ValueError(f"derivative order must be in [0, {degree}], got {deriv}")
    spl = BSpline(t, np.eye(K), degree)
    if deriv:
        spl = spl.derivative(deriv)
    brk = np.unique(t[degree:K + 1])
    x, wq = np.polynomial.legendre.leggauss(degree + 1 - deriv)
    half = 0.5 * np.diff(brk)
    mid = 0.5 * (brk[:-1] + brk[1:])
    pts = (mid[:, None] + half[:, None] * x[None, :]).ravel()
    wts = (half[:, None] * wq[None, :]).ravel()
    V = spl(pts)                                        # (n_points, K), nodes are interior
    M = (V * wts[:, None]).T @ V
    return 0.5 * (M + M.T)


def osullivan_penalty(knots, degree: int = 3, order: int = 2) -> np.ndarray:
    """O'Sullivan penalty P_jk = int B_j^(order) B_k^(order) du over the knot range, exact.

    Its null space is the polynomials of degree < order (dimension `order`).
    """
    if not 1 <= order <= degree:
        raise ValueError(f"penalty order must be in [1, {degree}], got {order}")
    return _interval_gram(knots, degree, order)


def bspline_gram_uniform(knots, degree: int = 3) -> np.ndarray:
    """Gram matrix int b(u) b(u)' du of the basis for u uniform on the knot range, exact."""
    return _interval_gram(knots, degree, 0)


def basis_uniform_mass(knots, degree: int = 3) -> np.ndarray:
    """int B_k du = (t_{k+degree+1} - t_k) / (degree + 1) for every basis function."""
    t = np.asarray(knots, dtype=np.float64)
    K = len(t) - degree - 1
    return (t[degree + 1:degree + 1 + K] - t[:K]) / (degree + 1)


def basis_mass(B, w) -> np.ndarray:
    """Weight fraction under each basis function: sum_c w_c B_k(u_c) / sum_c w_c."""
    w = np.asarray(w, dtype=np.float64)
    return np.asarray(B.T @ w, dtype=np.float64).ravel() / w.sum()


def max_tie_fraction(u, w) -> float:
    """Largest fraction of the weight sharing one value of u (tied pseudotime)."""
    u, w = np.asarray(u, dtype=np.float64), np.asarray(w, dtype=np.float64)
    if u.size == 0 or w.sum() <= 0:
        return float("nan")
    # Grouping cells according to the u value they fit and sum of their weights
    _, inv = np.unique(u, return_inverse=True)
    # Returns the highest value along u (highest weight sum)
    return float(np.bincount(inv, weights=w).max() / w.sum())


def basis_support_check(G, B, w, knots, degree, min_mass_ratio, max_cond_ratio=None) -> dict:
    """Do the cells support every basis function? 

    mass ratio: weight fraction under each basis function / its value for u uniform;
    condition ratio: cond(G / sum w) / cond(uniform-u Gram). Both are free of the
    weight scale. `max_cond_ratio=None` turns the condition guard off; the ratio is
    still computed. Returns the values, the worst basis index and the failed checks.
    """
    w = np.asarray(w, dtype=np.float64)
    ratio = basis_mass(B, w) / basis_uniform_mass(knots, degree)
    worst = int(np.argmin(ratio))
    with np.errstate(divide="ignore", invalid="ignore"):
        c_obs = np.linalg.cond(np.asarray(G, dtype=np.float64) / w.sum())
        c_ref = np.linalg.cond(bspline_gram_uniform(knots, degree))
    cond_ratio = float(c_obs / c_ref) if np.isfinite(c_obs) else float("inf")
    failed = []
    if not ratio[worst] >= min_mass_ratio:
        failed.append("basis mass")
    if max_cond_ratio is not None and not cond_ratio <= max_cond_ratio:
        failed.append("Gram condition")
    return dict(ok=not failed, failed=failed, mass_ratio_min=float(ratio[worst]),
                worst_basis=worst, cond_ratio=cond_ratio, mass_ratio=ratio)


def row_slice(Y, rows):
    """Rows of a cells x genes matrix; a sparse matrix stays sparse (CSR row slice)."""
    if sparse.issparse(Y):
        return Y.tocsr()[np.asarray(rows)]
    return Y[np.asarray(rows)]


def weighted_sufficient_stats(Y, rows, BW, w, detect=True) -> dict:
    """Everything the weighted spline fit needs from Y, as products.

    R = BW' Y (K x G), s = w'Y, yy = w'(Y*Y), det = w'1[Y != 0] (each G), with Y
    restricted to `rows` (None = Y is already restricted). BW = B o w and w are
    aligned with those rows; passing permuted (BW, w) gives the permutation null.
    A sparse Y is never densified: squares and indicators are taken on copies of its
    stored values, so explicit stored zeros do not count as detected.
    """
    Yl = Y if rows is None else row_slice(Y, rows)
    w = np.asarray(w, dtype=np.float64)
    if sparse.issparse(Yl):
        Yl = Yl.tocsr()
        R = (BW.T @ Yl).toarray()                       # K x G
        s = np.asarray(Yl.T @ w, dtype=np.float64).ravel()
        sq = Yl.copy()
        sq.data = sq.data.astype(np.float64) ** 2
        yy = np.asarray(sq.T @ w, dtype=np.float64).ravel()
        if detect:
            ind = Yl.copy()
            ind.data = (ind.data != 0).astype(np.float64)
            det = np.asarray(ind.T @ w, dtype=np.float64).ravel()
    else:
        Yl = np.asarray(Yl, dtype=np.float64)
        R = np.asarray(BW.T @ Yl, dtype=np.float64)
        s = w @ Yl
        yy = w @ (Yl * Yl)
        if detect:
            det = w @ (Yl != 0).astype(np.float64)
    out = dict(R=R, s=s, yy=yy)
    if detect:
        out["det"] = det
    return out


def demmler_reinsch(G, P, order: int) -> dict:
    """G = L L', L^-1 P L^-T = U diag(eigvals) U' with eigvals ascending.

    The first `order` eigenvalues (the penalty null space) are set to 0. Raises
    numpy.linalg.LinAlgError when G is not positive definite.
    """
    from scipy.linalg import solve_triangular
    G = np.asarray(G, dtype=np.float64)
    L = np.linalg.cholesky(G)
    Linv = solve_triangular(L, np.eye(G.shape[0]), lower=True)
    S = Linv @ np.asarray(P, dtype=np.float64) @ Linv.T
    eigvals, U = np.linalg.eigh(0.5 * (S + S.T))
    eigvals = np.maximum(eigvals, 0.0)
    eigvals[:order] = 0.0
    return dict(L=L, Linv=Linv, U=U, eigvals=eigvals,
                logdet_G=float(2.0 * np.sum(np.log(np.diag(L)))))


def dr_rotate(Linv, U, R) -> np.ndarray:
    """Z = U' L^-1 R: the sufficient statistics R in the Demmler-Reinsch basis."""
    return U.T @ (Linv @ R)


def dr_coefficients(Linv, U, Zs) -> np.ndarray:
    """beta = L^-T U Zs, with Zs the shrunk rotated coefficients Z / (1 + lambda eigvals)."""
    return Linv.T @ (U @ Zs)


def reml_lambda_grid(eigvals, order: int, n_grid: int = 60) -> np.ndarray:
    """Log-spaced lambda grid from 1e-3 / max eigval to 1e3 / smallest non-zero eigval.

    edf runs from about K down to about `order` across the grid. Scaling all weights
    by c scales the eigvals by 1/c and the grid by c, so edf at every grid index
    is unchanged (design D3).
    """
    pos = np.asarray(eigvals, dtype=np.float64)[order:]
    if pos.size == 0 or not np.all(pos > 0):
        raise ValueError("the penalty has no positive eigenvalue outside its null space")
    return np.logspace(np.log10(1e-3 / pos.max()), np.log10(1e3 / pos.min()), n_grid)


def reml_fit(Z, yy, eigvals, grid, n, order, return_path=False) -> dict:
    """REML choice of lambda per gene on `grid`, in the Demmler-Reinsch basis.

    V(lambda) = (n - m)/2 log Q + 1/2 sum_k log(1 + lambda e_k) - (K - m)/2 log lambda,
    which is the REML criterion up to a constant shared by all genes and lambdas
    (1/2 log|G| - 1/2 log|P|_+). Q = yy - sum_k Z_k^2 / (1 + lambda e_k) is the
    penalised weighted RSS. Returns, per gene: grid index, lambda, edge flag, Q,
    RSS, edf and the shrunk coefficients Zs; with `return_path`, also V (n_grid x G).
    """
    Z = np.asarray(Z, dtype=np.float64)
    e = np.asarray(eigvals, dtype=np.float64)
    K, n_genes = Z.shape
    Z2 = Z * Z
    yy = np.asarray(yy, dtype=np.float64)
    best_V = np.full(n_genes, np.inf)
    best_i = np.zeros(n_genes, dtype=np.int64)
    path = np.empty((len(grid), n_genes)) if return_path else None
    for i, lam in enumerate(grid):
        sh = 1.0 / (1.0 + lam * e)
        Q = np.maximum(yy - sh @ Z2, 0.0)
        with np.errstate(divide="ignore"):
            V = (0.5 * (n - order) * np.log(Q) + 0.5 * np.sum(np.log1p(lam * e))
                 - 0.5 * (K - order) * np.log(lam))
        if return_path:
            path[i] = V
        better = V < best_V
        best_V[better] = V[better]
        best_i[better] = i
    lam = np.asarray(grid)[best_i]
    sh = 1.0 / (1.0 + lam[None, :] * e[:, None])        # K x G
    Zs = Z * sh
    Q = np.maximum(yy - np.sum(Z2 * sh, axis=0), 0.0)
    rss = np.maximum(yy - np.sum(Z2 * sh * (2.0 - sh), axis=0), 0.0)
    out = dict(index=best_i, lam=lam, edge=(best_i == 0) | (best_i == len(grid) - 1),
               Q=Q, rss=rss, edf=np.sum(sh, axis=0), Zs=Zs)
    if return_path:
        out["V"] = path
    return out


def f_ratio(rss0, rss, edf, n) -> np.ndarray:
    """F = ((RSS0 - RSS)/(edf - 1)) / (RSS/(n - edf)); NaN where it is undefined."""
    rss0, rss, edf = (np.asarray(x, dtype=np.float64) for x in (rss0, rss, edf))
    with np.errstate(divide="ignore", invalid="ignore"):
        num = (rss0 - rss) / (edf - 1.0)
        den = rss / (n - edf)
        F = num / den
    bad = ~np.isfinite(F) | ~(den > 0) | ~(edf > 1.0) | ~(rss0 > 0)
    return np.where(bad, np.nan, F)


def curve_amplitude(Bg, beta) -> np.ndarray:
    """max - min over the grid of the curves Bg @ beta (one per column of beta)."""
    C = np.asarray(Bg @ beta, dtype=np.float64)
    return C.max(axis=0) - C.min(axis=0)


def detection_bins(detect, n_bins: int = 10) -> np.ndarray:
    """Equal-count bins (sizes differ by at most 1) by detection rank; ties broken by order.

    min(n_bins, len(detect)) bins, so with fewer axes than bins each axis is its own bin.
    """
    detect = np.asarray(detect, dtype=np.float64)
    m = detect.size
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    nb = min(int(n_bins), m)
    rank = np.empty(m, dtype=np.int64)
    rank[np.argsort(detect, kind="mergesort")] = np.arange(m)
    return (rank * nb) // m


def permutation_pvalues(F, F_null, detect, n_bins: int = 10) -> np.ndarray:
    """p = (1 + #{F* >= F}) / (1 + #F*) with null values pooled within detection bins.

    F (m,), F_null (B, m): the null values of each axis join that axis's bin (by its
    observed detection). Non-finite null values are left out of the pool; a
    non-finite F gets p = 1.
    """
    F = np.asarray(F, dtype=np.float64)
    F_null = np.asarray(F_null, dtype=np.float64).reshape(-1, F.size)
    p = np.ones(F.size)
    bins = detection_bins(detect, n_bins)
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        pool = F_null[:, idx].ravel()
        pool = np.sort(pool[np.isfinite(pool)])
        f = F[idx]
        ok = np.isfinite(f)
        n_ge = pool.size - np.searchsorted(pool, f[ok], side="left")
        p_b = np.ones(idx.size)
        p_b[ok] = (1.0 + n_ge) / (1.0 + pool.size)
        p[idx] = p_b
    return p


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
