"""
S4 -- portraits: the curves that distances compare, built from one fit run and one label run.

For each lineage the fitted curves are rebuilt from the spline coefficients on n_grid points of
u in [q_lo, q_hi], then normalized in four steps, every one a setting of the run:

    1. genes       screened   every gene that passes the gene-level screen (Simes + BH)
                   confirmed  only genes with at least one Holm-confirmed axis (old pipeline;
                              needs a label run made with gene_labels.py --confirm holm)
    2. axis scale  sigma      each axis divided by its residual SD (per gene, from the fit;
                              corrected to weights of mean 1, see SIGMA below)
                   median_amplitude   each modality divided by the median amplitude of its
                              usable axes in the lineage (the old s_m)
                   none
    3. centre      mean | start | none, then axes that are not used are set to 0:
                   flatten=False  an axis is used when it was tested (A2)
                   flatten=True   an axis is used only when Holm confirmed it (old pipeline;
                                  needs --confirm holm in gene_labels.py)
    4. size scale  rms        RMS distance from the gene's mean over the grid: with centre=mean,
                              the L2 distance becomes sqrt(2 (1 - correlation))
                   excursion  largest distance from the start point (does not depend on timing)
                   arclength  length of the curve (does not depend on timing; the elastic
                              shape space: |q|^2 = length)
                   none

`--distance` picks centre and scale when they are left on auto: l2 -> mean + rms,
elastic -> none + arclength, dtw / frechet -> start + excursion (centre and scale that depend on
timing would put timing back into a distance meant to ignore it).

`split` (default on) writes genes with an enhancer link as 3D sets (E, P, D) and genes without as
2D sets (E, P): a D axis filled with zeros would read as "D is flat". Off: one set, D set to 0
where it does not apply.

SIGMA: lineage_fit.py and lineage_fit_mgcv.py fit with weights w~ * N (N = all cells of the
dataset) and store sigma2 = RSS / (n - edf) with n = cells of the lineage, so the stored value is
N / n times the per-cell residual variance. It is multiplied by n / N here. Within a lineage the
factor cancels in the size scale; across lineages it would not.

Outputs: <output>/<dataset>/portraits/<domain>/<engine>/<fit>/<label>/<portrait run>/
    <code>__<dim>.h5ad   X = normalized portraits (genes x M*P, E_000.. D_049), layers
                         fitted (original units) and z (after steps 2-3, before step 4),
                         obs = label columns + sigma, range of z, energy share per axis,
                         strength, gene scale; uns = normalization and identifiers
    portraits.tsv, config.json

    python portraits.py --dataset share_seq --tool palantir --fit-run mgcv/<fit run> \
        --distance l2
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd

import runs
import utils
from lineage import fmt, write_config
from lineage_fit import DEGREE, MODALITIES, write_table

STAGE = "portraits"
TABLE = "portraits.tsv"
GENE_SETS = ("screened", "confirmed")
AXIS_SCALES = ("sigma", "median_amplitude", "none")
CENTRES = ("mean", "start", "none")
SCALES = ("rms", "excursion", "arclength", "none")
DISTANCE_DEFAULTS = {"l2": ("mean", "rms"), "elastic": ("none", "arclength"),
                     "dtw": ("start", "excursion"), "frechet": ("start", "excursion")}
TIMING_FREE_CENTRES = ("start", "none")
TIMING_FREE_SCALES = ("excursion", "arclength", "none")
TABLE_COLUMNS = ["code", "set", "dataset", "tool", "lineage", "dim", "status", "reasons",
                 "n_candidates", "n_genes", "n_dropped_zero"] + \
                [f"median_energy_{m}" for m in MODALITIES] + \
                [f"n_used_{m}" for m in MODALITIES] + ["timestamp"]


@dataclass
class PortraitConfig:
    genes: str = "screened"
    flatten: bool = False
    axis_scale: str = "sigma"
    distance: str = "l2"
    centre: str = "auto"
    scale: str = "auto"
    n_grid: int = 50
    split: bool = True
    min_genes: int = 3

    def __post_init__(self):
        checks = (("genes", GENE_SETS), ("axis_scale", AXIS_SCALES),
                  ("distance", tuple(DISTANCE_DEFAULTS)), ("centre", CENTRES + ("auto",)),
                  ("scale", SCALES + ("auto",)))
        for name, allowed in checks:
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if int(self.n_grid) < 3:
            raise ValueError(f"n_grid must be >= 3, got {self.n_grid}")
        if int(self.min_genes) < 2:
            raise ValueError(f"min_genes must be >= 2, got {self.min_genes}")

    @property
    def centre_used(self) -> str:
        return DISTANCE_DEFAULTS[self.distance][0] if self.centre == "auto" else self.centre

    @property
    def scale_used(self) -> str:
        return DISTANCE_DEFAULTS[self.distance][1] if self.scale == "auto" else self.scale

    def normalization(self) -> dict:
        """What downstream stages need to know (and check) about these portraits."""
        return dict(genes=self.genes, flatten=bool(self.flatten), axis_scale=self.axis_scale,
                    centre=self.centre_used, scale=self.scale_used, n_grid=int(self.n_grid),
                    split=bool(self.split), timing_free=self.timing_free())

    def timing_free(self) -> bool:
        return self.centre_used in TIMING_FREE_CENTRES and self.scale_used in TIMING_FREE_SCALES


def run_name(c: PortraitConfig) -> str:
    """e.g. genesscreened_flattenfalse_axissigma_centremean_scalerms_grid50_splittrue.
    Centre and scale are the resolved ones, so `distance` itself is not part of the name."""
    return (f"genes{c.genes}_flatten{fmt(bool(c.flatten))}_axis{c.axis_scale}"
            f"_centre{c.centre_used}_scale{c.scale_used}_grid{fmt(int(c.n_grid))}"
            f"_split{fmt(bool(c.split))}")


# ========================================================== normalization (shared)
def centre_curves(C: np.ndarray, how: str) -> np.ndarray:
    """(G, P, M) curves minus their grid mean, their start point, or nothing."""
    if how == "mean":
        return C - C.mean(axis=1, keepdims=True)
    if how == "start":
        return C - C[:, :1, :]
    return C.copy()


def size_of(Z: np.ndarray, how: str) -> np.ndarray:
    """(G,) size of (G, P, M) curves used to bring every gene to unit size."""
    if how == "rms":
        dev = Z - Z.mean(axis=1, keepdims=True)
        return np.sqrt(np.mean(np.sum(dev ** 2, axis=2), axis=1))
    if how == "excursion":
        return np.max(np.linalg.norm(Z - Z[:, :1, :], axis=2), axis=1)
    if how == "arclength":
        return np.sum(np.linalg.norm(np.diff(Z, axis=1), axis=2), axis=1)
    return np.ones(Z.shape[0])


def scale_to_unit(Z: np.ndarray, how: str, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """(X, size): Z divided by its size; genes of size <= eps are returned unchanged (size 0)."""
    s = size_of(Z, how)
    X = Z / np.where(s > eps, s, 1.0)[:, None, None]
    return X, np.where(s > eps, s, 0.0)


# ============================================================================ inputs
def fitted_curves(fit: ad.AnnData, u: np.ndarray) -> np.ndarray:
    """(G, len(u), 3) curves from the clamped B-spline coefficients of a regcurve / mgcv fit."""
    meta = fit.uns["lineage_fit"]
    if "K" not in meta or "knots" not in meta:
        raise ValueError(f"{meta.get('code')}: the fit file has no spline coefficients (K, knots); "
                         f"only regcurve and mgcv fits are supported")
    K = int(meta["K"])
    Bg = utils.bspline_basis(u, np.asarray(meta["knots"], dtype=np.float64),
                             int(meta.get("degree", DEGREE))).toarray()
    coef = np.asarray(fit.X, dtype=np.float64).reshape(fit.n_obs, len(MODALITIES), K)
    return np.einsum("pk,gmk->gpm", Bg, coef)


def residual_sd(fit: ad.AnnData) -> tuple[np.ndarray, float]:
    """(G, 3) per-cell residual SD for weights of mean 1, and the factor applied to sigma2."""
    meta = fit.uns["lineage_fit"]
    factor = float(meta["n"]) / float(meta["N"])
    s2 = np.column_stack([fit.obs[f"sigma2_{m}"].to_numpy(dtype=np.float64) for m in MODALITIES])
    with np.errstate(invalid="ignore"):
        return np.sqrt(s2 * factor), factor


TESTED_STATES = ("tested", "flat", "dynamic")       # "tested": label runs without Holm
LABEL_COLUMNS = (["screened", "q_screen", "p_screen", "category", "n_dynamic", "pattern",
                  "has_enhancer_link"]
                 + [f"{k}_{m}" for m in MODALITIES for k in ("detect", "state", "p", "mean")])


# ============================================================================ build
def build_lineage(fit: ad.AnnData, labels: ad.AnnData, cfg: PortraitConfig) -> dict:
    """Portrait sets of one lineage: {dim: dict(X, Z, F, obs, ...)} and report rows."""
    meta = fit.uns["lineage_fit"]
    lab = labels.obs
    if not lab.index.equals(fit.obs.index):
        lab = lab.reindex(fit.obs.index)
    u = utils.u_grid(float(meta["q_lo"]), float(meta["q_hi"]), int(cfg.n_grid))
    F = fitted_curves(fit, u)                                          # (G, P, 3)
    sigma, factor = residual_sd(fit)
    finite = np.isfinite(F).all(axis=1)                                # (G, 3)
    state = np.column_stack([lab[f"state_{m}"].astype(str).to_numpy() for m in MODALITIES])
    tested = np.isin(state, TESTED_STATES) & finite
    used = (state == "dynamic") & finite if cfg.flatten else tested.copy()
    if cfg.axis_scale == "sigma":
        used &= np.isfinite(sigma) & (sigma > 0)
    has_link = lab["has_enhancer_link"].to_numpy(dtype=bool)
    select = (lab["screened"].to_numpy(dtype=bool) if cfg.genes == "screened"
              else lab["n_dynamic"].to_numpy(dtype=float) >= 1)

    # step 2: axis scale
    with warnings.catch_warnings():                                    # failed mgcv fits: NaN curves
        warnings.simplefilter("ignore", RuntimeWarning)
        amplitude = np.where(finite, np.nanmax(F, axis=1) - np.nanmin(F, axis=1), np.nan)
    s_m = np.full(len(MODALITIES), np.nan)
    if cfg.axis_scale == "sigma":
        A = F / np.where(used, sigma, 1.0)[:, None, :]
    elif cfg.axis_scale == "median_amplitude":
        for j in range(len(MODALITIES)):
            if tested[:, j].any():
                s_m[j] = float(np.nanmedian(amplitude[tested[:, j], j]))
        A = F / np.where(np.isfinite(s_m) & (s_m > 0), s_m, 1.0)[None, None, :]
    else:
        A = F.copy()
    # step 3: centre, unused axes to 0
    Z = centre_curves(np.nan_to_num(A), cfg.centre_used)
    Z[~np.broadcast_to(used[:, None, :], Z.shape)] = 0.0

    dims = [("3d", has_link, [0, 1, 2]), ("2d", ~has_link, [0, 1])] if cfg.split \
        else [("all", np.ones_like(has_link), [0, 1, 2])]
    out = {}
    for dim, in_dim, axes in dims:
        idx = np.flatnonzero(select & in_dim)
        Zd = Z[idx][:, :, axes]
        X, size = scale_to_unit(Zd, cfg.scale_used)
        keep = size > 0
        rng = Zd.max(axis=1) - Zd.min(axis=1)                          # (g, M) range of z
        sq = np.sum(Zd ** 2, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            energy = sq / sq.sum(axis=1, keepdims=True)
            strength = np.log10(np.max(rng, axis=1))
        genes = fit.obs.index[idx]
        obs = lab.loc[genes, [c for c in LABEL_COLUMNS if c in lab.columns]].copy()
        mods = [MODALITIES[a] for a in axes]
        for k, (a, m) in enumerate(zip(axes, mods)):
            obs[f"sigma_{m}"] = sigma[idx, a]
            obs[f"used_{m}"] = used[idx, a]
            obs[f"range_z_{m}"] = rng[:, k]
            obs[f"energy_{m}"] = energy[:, k]
        obs["strength"] = strength
        obs["gene_scale"] = size
        out[dim] = dict(X=X[keep], Z=Zd[keep], F=F[idx][keep][:, :, axes], obs=obs[keep],
                        modalities=mods, n_candidates=int(idx.size),
                        n_dropped_zero=int((~keep).sum()))
    return dict(sets=out, u=u, s_m=s_m, sigma_factor=factor)


def to_anndata(entry: dict, u: np.ndarray) -> ad.AnnData:
    G, P, M = entry["X"].shape
    mods = entry["modalities"]
    flat = lambda T: np.asarray(T).transpose(0, 2, 1).reshape(T.shape[0], M * P)
    var = pd.DataFrame(dict(modality=np.repeat(mods, P), u=np.tile(u, M)),
                       index=[f"{m}_{i:03d}" for m in mods for i in range(P)])
    a = ad.AnnData(X=flat(entry["X"]).astype(np.float64), obs=entry["obs"].copy(), var=var)
    a.layers["z"] = flat(entry["Z"]).astype(np.float64)
    a.layers["fitted"] = flat(entry["F"]).astype(np.float64)
    return a


def load_set(path: str) -> dict:
    """A portrait set as arrays: X, Z, F of shape (G, P, M), u, genes, obs, uns."""
    a = ad.read_h5ad(path)
    u = np.asarray(a.uns["u_grid"], dtype=np.float64)
    mods = list(a.uns["modalities"])
    G, P, M = a.n_obs, len(u), len(mods)
    cube = lambda T: np.asarray(T, dtype=np.float64).reshape(G, M, P).transpose(0, 2, 1)
    return dict(X=cube(a.X), Z=cube(a.layers["z"]), F=cube(a.layers["fitted"]), u=u,
                genes=pd.Index(a.obs_names).astype(str), obs=a.obs.copy(), uns=dict(a.uns),
                modalities=mods)


# ============================================================================== run
def run(dataset: str, tool: str, output: str, given: dict, lineages=None, **cfg) -> dict:
    config = PortraitConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "label_run", given)
    fit_folder = runs.stage_dir(output, dataset, "lineage_fit", chain[:2])
    label_folder = runs.stage_dir(output, dataset, "gene_labels", chain[:3])
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    confirm = runs.read_config(label_folder).get("config", {}).get("confirm", "holm")
    if (config.flatten or config.genes == "confirmed") and confirm != "holm":
        raise ValueError(f"--flatten and --genes confirmed need per-axis Holm calls, but label run "
                         f"{chain[2]} was made with --confirm {confirm}: run gene_labels.py "
                         f"--confirm holm and pass that run with --label-run")
    label_files = runs.code_files(label_folder, dataset, tool, codes)
    if not label_files:
        raise FileNotFoundError(f"no label file in {label_folder} for {dataset}/{tool} --- run "
                                f"python gene_labels.py first")
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=asdict(config),
                 normalization=config.normalization())
    timestamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for lf in label_files:
        code = os.path.basename(lf)[:-len(".h5ad")]
        fpath = os.path.join(fit_folder, f"{code}.h5ad")
        if not os.path.exists(fpath):
            warnings.warn(f"{code}: no fit file {fpath}; skipped")
            continue
        fit, labels = ad.read_h5ad(fpath), ad.read_h5ad(lf)
        meta = fit.uns["lineage_fit"]
        res = build_lineage(fit, labels, config)
        for dim, e in res["sets"].items():
            sid = runs.set_id(code, dim)
            G = e["X"].shape[0]
            row = dict(code=code, set=sid, dataset=dataset, tool=tool, lineage=meta["lineage"],
                       dim=dim, n_candidates=e["n_candidates"], n_genes=G,
                       n_dropped_zero=e["n_dropped_zero"], timestamp=timestamp)
            for m in e["modalities"]:
                row[f"median_energy_{m}"] = float(np.nanmedian(e["obs"][f"energy_{m}"])) if G else np.nan
                row[f"n_used_{m}"] = int(e["obs"][f"used_{m}"].sum())
            if G < config.min_genes:
                row.update(status="skipped", reasons=f"{G} genes < min_genes {config.min_genes}")
                rows.append(row)
                print(f"{meta['lineage']} {dim}: {G} genes, skipped")
                continue
            a = to_anndata(e, res["u"])
            a.uns.update(code=code, set=sid, dim=dim, dataset=dataset, tool=tool,
                         lineage=str(meta["lineage"]), modalities=e["modalities"],
                         u_grid=res["u"], normalization=config.normalization(),
                         s_m=res["s_m"], sigma_factor=res["sigma_factor"],
                         runs=dict(zip(runs.CHAIN, chain + [name])),
                         engine=str(meta.get("engine", "regcurve")), timestamp=timestamp)
            os.makedirs(out_dir, exist_ok=True)
            a.write_h5ad(os.path.join(out_dir, f"{sid}.h5ad"), compression="gzip")
            row.update(status="written", reasons="")
            rows.append(row)
            energies = ", ".join(f"{m} {row[f'median_energy_{m}']:.2f}" for m in e["modalities"])
            print(f"{meta['lineage']} {dim}: {G} genes (of {e['n_candidates']}), median energy "
                  f"share {energies}")
    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(rows), dataset, tool, TABLE_COLUMNS,
                codes=None if codes is None else list(codes))
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, rows=rows)


if __name__ == "__main__":
    d = PortraitConfig()
    p = argparse.ArgumentParser()
    runs.add_common_args(p, "label_run")
    p.add_argument("--genes", default=d.genes, choices=GENE_SETS)
    p.add_argument("--flatten", action=argparse.BooleanOptionalAction, default=d.flatten,
                   help="set axes not confirmed by Holm to 0 (old pipeline)")
    p.add_argument("--axis-scale", default=d.axis_scale, choices=AXIS_SCALES)
    p.add_argument("--distance", default=d.distance, choices=tuple(DISTANCE_DEFAULTS),
                   help="distance these portraits are meant for: sets --centre/--scale on auto")
    p.add_argument("--centre", default=d.centre, choices=CENTRES + ("auto",))
    p.add_argument("--scale", default=d.scale, choices=SCALES + ("auto",))
    p.add_argument("--n-grid", type=int, default=d.n_grid)
    p.add_argument("--split", action=argparse.BooleanOptionalAction, default=d.split,
                   help="3D sets for enhancer-linked genes, 2D (E, P) sets for the others")
    p.add_argument("--min-genes", type=int, default=d.min_genes)
    a = p.parse_args()
    cfg = dict(genes=a.genes, flatten=a.flatten, axis_scale=a.axis_scale, distance=a.distance,
               centre=a.centre, scale=a.scale, n_grid=a.n_grid, split=a.split,
               min_genes=a.min_genes)
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, **cfg)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
