"""
S3b -- gene labels: which genes change along each lineage (gene-level screen).

For every gene of a fit run (regcurve or mgcv):

1. Testable axes: the axis applies (D needs an enhancer link), its weighted detection is at
   least min_detect, the engine fitted it (finite edf: mgcv can fail a fit) and it has at least
   one finite null F value.
2. Per-axis permutation p-values from the observed F and its B permutation nulls:
       binned  null F values pooled over the tested axes of the same modality and detection bin
               (n_bins equal-count bins; n_bins = 1 pools the whole modality). Assumes the null
               distribution of F is the same within a bin; smallest p ~ 1 / (1 + B * axes per bin).
       gene    each axis against its own B null values only: p = (1 + #{F*_b >= F}) / (1 + B_valid).
               No pooling assumption; smallest p = 1 / (1 + B), so it needs B >= 1000.
   Non-finite null values (permuted fits with edf <= 1) are left out; this is slightly conservative.
3. Gene-level screen: Simes p-value over the tested axes of each gene, then Benjamini-Hochberg
   across the genes with at least one tested axis; screened = q < alpha. At most a fraction alpha
   of the screened genes are expected to be non-dynamic on every axis. No claim is made per axis.
4. Optional per-axis confirmation (confirm = holm): Holm at alpha within each screened gene.
   Off by default. It is needed only to rebuild the old pipeline's flattened portraits
   (portraits.py --flatten); its per-axis calls carry the power imbalance between E and P/D.

Axis states in the label table: n/a (D without an enhancer link), untested, tested
(confirm = none) or flat / dynamic (confirm = holm).

Outputs: <output>/<dataset>/gene_labels/<domain run>/<engine>/<fit run>/<label run>/
    <code>.h5ad (obs = label table), <code>_not_screened.tsv, gene_labels.tsv,
    gene_labels_detection.tsv, config.json
Portraits are built by portraits.py, not here.

    python gene_labels.py --dataset share_seq --tool palantir --fit-run mgcv/<fit run>
    python gene_labels.py ... --pvalue gene                  # fits with --n-perm >= 1000
    python gene_labels.py ... --confirm holm                 # for portraits.py --flatten
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd

import utils
from lineage import OUTPUT, TOOLS, choose_run, fmt, resolve_domain_run, write_config
from lineage_fit import DEGREE, MODALITIES, fit_dir, write_table

PVALUE_MODES = ("binned", "gene")
CONFIRM_MODES = ("none", "holm")
GENE_MODE_MIN_B = 1000
AMPLITUDE_GRID = 100                       # points of u for the descriptive amplitude column
CATEGORIES = ("untested", "not_screened", "screened", "unconfirmed",
              "E", "P", "D", "EP", "ED", "PD", "EPD")
SYMBOL = {"dynamic": "+", "flat": "-", "tested": "o", "untested": ".", "n/a": "x"}
TABLE = "gene_labels.tsv"                       # both tables: one per label run folder
DETECTION_TABLE = "gene_labels_detection.tsv"
TABLE_COLUMNS = ([ "code", "dataset", "tool", "lineage", "status", "reasons", "n_genes",
                   "n_tested_genes", "n_screened_genes"]
                 + [f"n_{c}" for c in CATEGORIES]
                 + [f"n_tested_{m}" for m in MODALITIES]
                 + [f"n_no_null_{m}" for m in MODALITIES]
                 + [f"n_unfitted_{m}" for m in MODALITIES]
                 + [f"n_at_floor_{m}" for m in MODALITIES]
                 + [f"n_edge_{m}" for m in MODALITIES]
                 + ["p_floor", "pvalue", "n_bins", "confirm", "alpha", "min_detect", "n_perm",
                    "fit_timestamp", "timestamp"])
DETECTION_COLUMNS = ["code", "dataset", "tool", "lineage", "category", "modality", "n_genes",
                     "detect_median", "detect_q25", "detect_q75", "frac_tested", "frac_na"]


@dataclass
class LabelConfig:
    alpha: float = 0.05
    min_detect: float = 0.05
    pvalue: str = "binned"
    n_bins: int = 10
    confirm: str = "none"

    def __post_init__(self):
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not 0.0 <= self.min_detect <= 1.0:
            raise ValueError(f"min_detect must be in [0, 1], got {self.min_detect}")
        if self.pvalue not in PVALUE_MODES:
            raise ValueError(f"pvalue must be one of {PVALUE_MODES}, got {self.pvalue!r}")
        if int(self.n_bins) < 1:
            raise ValueError(f"n_bins must be >= 1, got {self.n_bins}")
        if self.confirm not in CONFIRM_MODES:
            raise ValueError(f"confirm must be one of {CONFIRM_MODES}, got {self.confirm!r}")

    def check_n_perm(self, n_perm: int, source: str) -> None:
        """gene mode: an axis's own B nulls must be able to reach alpha. Not needed when binned,
        where a bin pools B x (axes in the bin) null values."""
        if self.pvalue == "gene" and n_perm * self.alpha < 1.0 - 1e-9:
            raise ValueError(f"{source}: n_perm = {n_perm} is below 1/alpha = {1.0 / self.alpha:g}: "
                             f"with --pvalue gene the smallest p-value could not reach alpha; use "
                             f"--pvalue binned or refit with more permutations")


def run_name(c: dict) -> str:
    """Name of a label run, e.g. alpha0.05_det0.05_pvbinned10_confirmnone, alpha0.05_det0.05_pvgene_confirmholm."""
    pv = f"binned{fmt(int(c['n_bins']))}" if c["pvalue"] == "binned" else "gene"
    return f"alpha{fmt(c['alpha'])}_det{fmt(c['min_detect'])}_pv{pv}_confirm{c['confirm']}"


# ===================================================================== p-values
def binned_pvalues(F, F_null, detect, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Null values pooled within detection bins (the rule of utils.permutation_pvalues).

    F (m,), F_null (m, B). Returns p and each axis's smallest attainable p. A non-finite F gets
    p = 1; a bin with no finite null value gets p = NaN.
    """
    F = np.asarray(F, dtype=np.float64)
    F_null = np.asarray(F_null, dtype=np.float64).reshape(F.size, -1)
    p, floor = np.ones(F.size), np.full(F.size, np.nan)
    bins = utils.detection_bins(detect, n_bins)
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        pool = F_null[idx].ravel()
        pool = np.sort(pool[np.isfinite(pool)])
        if pool.size == 0:
            p[idx] = np.nan
            continue
        f = F[idx]
        ok = np.isfinite(f)
        p_b = np.ones(idx.size)
        p_b[ok] = (1.0 + pool.size - np.searchsorted(pool, f[ok], side="left")) / (1.0 + pool.size)
        p[idx] = p_b
        floor[idx] = 1.0 / (1.0 + pool.size)
    return p, floor


def gene_pvalues(F, F_null) -> tuple[np.ndarray, np.ndarray]:
    """Each axis against its own null values: p = (1 + #{F*_b >= F}) / (1 + B_valid).

    F (m,), F_null (m, B). A non-finite F gets p = 1; no finite null value gives p = NaN.
    """
    F = np.asarray(F, dtype=np.float64)
    F_null = np.asarray(F_null, dtype=np.float64).reshape(F.size, -1)
    valid = np.isfinite(F_null)
    n_valid = valid.sum(1)
    with np.errstate(invalid="ignore"):
        n_ge = (np.where(valid, F_null, -np.inf) >= F[:, None]).sum(1)
    p = (1.0 + n_ge) / (1.0 + n_valid)
    p[~np.isfinite(F)] = 1.0
    p[n_valid == 0] = np.nan
    return p, 1.0 / (1.0 + n_valid)


def axis_pvalues(fit: ad.AnnData, tested: np.ndarray, cfg: LabelConfig):
    """(G, 3) permutation p-values and attainable minima; NaN where the axis is not tested."""
    p = np.full(tested.shape, np.nan)
    floor = np.full(tested.shape, np.nan)
    for j, m in enumerate(MODALITIES):
        idx = np.flatnonzero(tested[:, j])
        if not idx.size:
            continue
        F = fit.obs[f"F_{m}"].to_numpy(dtype=np.float64)[idx]
        F_null = np.asarray(fit.obsm[f"F_null_{m}"], dtype=np.float64)[idx]      # (m, B)
        if cfg.pvalue == "gene":
            p[idx, j], floor[idx, j] = gene_pvalues(F, F_null)
        else:
            det = fit.obs[f"detect_{m}"].to_numpy(dtype=np.float64)[idx]
            p[idx, j], floor[idx, j] = binned_pvalues(F, F_null, det, cfg.n_bins)
    return p, floor


# ======================================================================= labels
def simes(p: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Simes p-value of each row over its tested entries; NaN for rows with none tested."""
    k = tested.sum(1)
    ps = np.sort(np.where(tested, p, np.inf), axis=1)
    ranks = np.arange(1, p.shape[1] + 1)
    with np.errstate(invalid="ignore"):
        vals = np.where(ranks[None, :] <= k[:, None], ps * k[:, None] / ranks[None, :], np.inf)
    out = np.minimum(vals.min(1), 1.0)
    return np.where(k > 0, out, np.nan)


def holm(p: np.ndarray, tested: np.ndarray, alpha: float) -> np.ndarray:
    """Plain Holm step-down at alpha within each row, over its tested entries."""
    k = tested.sum(1)
    pf = np.where(tested, p, np.inf)
    order = np.argsort(pf, axis=1, kind="mergesort")
    ps = np.take_along_axis(pf, order, axis=1)
    step = np.arange(p.shape[1])
    thresh = alpha / np.maximum(k[:, None] - step[None, :], 1)
    ok = (ps <= thresh) & (step[None, :] < k[:, None])
    passed = np.cumprod(ok, axis=1).astype(bool)
    out = np.zeros_like(passed)
    np.put_along_axis(out, order, passed, axis=1)
    return out


def label_genes(p: np.ndarray, tested: np.ndarray, applicable: np.ndarray, alpha: float,
                confirm: str = "none") -> dict:
    """Screen (Simes + BH); with confirm = holm, also per-axis Holm within screened genes."""
    G = p.shape[0]
    has = tested.any(1)
    p_screen = simes(p, tested)
    q_screen = np.full(G, np.nan)
    if has.any():
        q_screen[has] = utils.bh(p_screen[has])
    screened = has & (np.nan_to_num(q_screen, nan=1.0) < alpha)
    category = np.where(~has, "untested", np.where(~screened, "not_screened", "screened")).astype(object)
    if confirm == "holm":
        dynamic = holm(p, tested, alpha) & screened[:, None]
        state = np.where(~applicable, "n/a",
                         np.where(~tested, "untested", np.where(dynamic, "dynamic", "flat")))
        names = np.array(MODALITIES)
        combo = np.array(["".join(names[row]) for row in dynamic], dtype=object)
        category = np.where(screened & (combo == ""), "unconfirmed",
                            np.where(screened, combo, category)).astype(object)
        n_dynamic = dynamic.sum(1)
    else:
        state = np.where(~applicable, "n/a", np.where(~tested, "untested", "tested"))
        n_dynamic = np.full(G, -1)                   # no per-axis calls
    pattern = np.array(["".join(f"{m}{SYMBOL[s]}" for m, s in zip(MODALITIES, row))
                        for row in state], dtype=object)
    return dict(p_screen=p_screen, q_screen=q_screen, screened=screened, state=state,
                category=category, n_dynamic=n_dynamic, pattern=pattern, has=has)


def axis_qvalues(table: pd.DataFrame, modalities=MODALITIES) -> pd.DataFrame:
    """q_<axis>: BH per modality over all genes of a label table with that axis tested, before
    gene selection. Axes that were not tested get NaN."""
    out = pd.DataFrame(index=table.index.astype(str))
    for m in modalities:
        p = table[f"p_{m}"].to_numpy(dtype=np.float64)
        state = table[f"state_{m}"].astype(str).to_numpy()
        tested = np.isin(state, ("tested", "flat", "dynamic")) & np.isfinite(p)
        q = np.full(len(table), np.nan)
        q[tested] = utils.bh(p[tested])
        out[f"q_{m}"] = q
    return out


def fitted_amplitude(fit: ad.AnnData) -> np.ndarray:
    """(G, 3) max - min of the fitted curves on AMPLITUDE_GRID points of u (descriptive)."""
    meta = fit.uns["lineage_fit"]
    u = utils.u_grid(float(meta["q_lo"]), float(meta["q_hi"]), AMPLITUDE_GRID)
    K = int(meta["K"])
    Bg = utils.bspline_basis(u, np.asarray(meta["knots"], dtype=np.float64),
                             int(meta.get("degree", DEGREE))).toarray()
    coef = np.asarray(fit.X, dtype=np.float64).reshape(fit.n_obs, len(MODALITIES), K)
    C = np.einsum("pk,gmk->gpm", Bg, coef)
    return C.max(1) - C.min(1)                      # NaN where an mgcv fit failed


def label_lineage(fit: ad.AnnData, cfg: LabelConfig, timestamp: str) -> dict:
    """Labels of one fit file: the label table and its report rows."""
    meta = fit.uns["lineage_fit"]
    n_perm = int(meta["n_perm"])
    cfg.check_n_perm(n_perm, str(meta["code"]))
    obs = fit.obs
    detect = np.column_stack([obs[f"detect_{m}"].to_numpy(dtype=np.float64) for m in MODALITIES])
    edf = np.column_stack([obs[f"edf_{m}"].to_numpy(dtype=np.float64) for m in MODALITIES])
    has_link = obs["has_enhancer_link"].to_numpy(dtype=bool)
    applicable = np.ones_like(detect, dtype=bool)
    applicable[:, MODALITIES.index("D")] = has_link
    detected = applicable & (detect >= cfg.min_detect)
    unfitted = detected & ~np.isfinite(edf)
    tested = detected & np.isfinite(edf)

    p, floor = axis_pvalues(fit, tested, cfg)
    no_null = tested & ~np.isfinite(p)
    tested &= np.isfinite(p)
    at_floor = tested & (p <= floor * (1.0 + 1e-9))
    lab = label_genes(p, tested, applicable, cfg.alpha, cfg.confirm)
    amplitude = fitted_amplitude(fit)

    table = pd.DataFrame(index=obs.index.copy())
    for j, m in enumerate(MODALITIES):
        table[f"detect_{m}"] = detect[:, j]
        table[f"state_{m}"] = lab["state"][:, j]
        table[f"p_{m}"] = p[:, j]
        table[f"p_floor_{m}"] = floor[:, j]
        table[f"amplitude_{m}"] = amplitude[:, j]
        table[f"mean_{m}"] = obs[f"mean_{m}"].to_numpy(dtype=np.float64)
        table[f"lam_edge_{m}"] = obs[f"lam_edge_{m}"].to_numpy(dtype=bool)
    table["p_screen"] = lab["p_screen"]
    table["q_screen"] = lab["q_screen"]
    table["screened"] = lab["screened"]
    table["category"] = pd.Categorical(lab["category"], categories=list(CATEGORIES))
    table["n_dynamic"] = lab["n_dynamic"]
    table["pattern"] = lab["pattern"]
    table["has_enhancer_link"] = has_link

    cat = table["category"].astype(str).to_numpy()
    row = dict(code=meta["code"], dataset=meta["dataset"], tool=meta["tool"],
               lineage=meta["lineage"], status="labelled", reasons="", n_genes=int(fit.n_obs),
               n_tested_genes=int(lab["has"].sum()), n_screened_genes=int(lab["screened"].sum()),
               p_floor=float(np.nanmin(floor[tested])) if tested.any() else np.nan,
               pvalue=cfg.pvalue, n_bins=int(cfg.n_bins), confirm=cfg.confirm, alpha=cfg.alpha,
               min_detect=cfg.min_detect, n_perm=n_perm, fit_timestamp=meta["timestamp"],
               timestamp=timestamp)
    for c in CATEGORIES:
        row[f"n_{c}"] = int((cat == c).sum())
    for j, m in enumerate(MODALITIES):
        row[f"n_tested_{m}"] = int(tested[:, j].sum())
        row[f"n_no_null_{m}"] = int(no_null[:, j].sum())
        row[f"n_unfitted_{m}"] = int(unfitted[:, j].sum())
        row[f"n_at_floor_{m}"] = int(at_floor[:, j].sum())
        row[f"n_edge_{m}"] = int((table[f"lam_edge_{m}"].to_numpy() & tested[:, j]).sum())

    det_rows = []
    for c in CATEGORIES:
        sel = cat == c
        if not sel.any():
            continue
        for j, m in enumerate(MODALITIES):
            d = detect[sel, j]
            det_rows.append(dict(code=meta["code"], dataset=meta["dataset"], tool=meta["tool"],
                                 lineage=meta["lineage"], category=c, modality=m,
                                 n_genes=int(sel.sum()), detect_median=float(np.median(d)),
                                 detect_q25=float(np.quantile(d, 0.25)),
                                 detect_q75=float(np.quantile(d, 0.75)),
                                 frac_tested=float(tested[sel, j].mean()),
                                 frac_na=float((~applicable[sel, j]).mean())))
    return dict(table=table, row=row, det_rows=det_rows)


# ======================================================================= files
def label_dir(output: str, dataset: str, domain_run: str, fit_run: str, label_run: str) -> str:
    return os.path.join(output, dataset, "gene_labels", domain_run, fit_run, label_run)


def resolve_fit_run(output: str, dataset: str, domain_run: str, fit_run: str | None = None) -> str:
    """The given `<engine>/<name>` fit run (checked), or the only one there is."""
    root = os.path.join(output, dataset, "lineage_fit", domain_run)
    if fit_run:
        if not os.path.isdir(os.path.join(root, fit_run)):
            raise FileNotFoundError(f"no fit run {os.path.join(root, fit_run)}")
        return fit_run
    found = sorted(os.path.relpath(d, root) for d in glob.glob(os.path.join(root, "*", "*"))
                   if os.path.isdir(d))
    return choose_run(found, "fit run", root, "--fit-run")


def label_paths(out_dir: str, code: str) -> dict:
    return dict(labels=os.path.join(out_dir, f"{code}.h5ad"),
                not_screened=os.path.join(out_dir, f"{code}_not_screened.tsv"))


def write_lineage(res: dict, fit: ad.AnnData, cfg: LabelConfig, out_dir: str) -> None:
    meta = fit.uns["lineage_fit"]
    paths = label_paths(out_dir, str(meta["code"]))
    os.makedirs(out_dir, exist_ok=True)
    lab = ad.AnnData(obs=res["table"])
    lab.uns["gene_labels"] = dict(code=meta["code"], dataset=meta["dataset"], tool=meta["tool"],
                                  lineage=meta["lineage"], fit_timestamp=meta["timestamp"],
                                  timestamp=res["row"]["timestamp"], config=asdict(cfg),
                                  n_perm=int(meta["n_perm"]), modalities=list(MODALITIES))
    lab.write_h5ad(paths["labels"], compression="gzip")
    t = res["table"]
    t.loc[~t["screened"].to_numpy(dtype=bool),
          ["category", "pattern"] + [f"{k}_{m}" for m in MODALITIES for k in ("detect", "p")]
          ].to_csv(paths["not_screened"], sep="\t", index_label="gene")


def _fit_files(folder: str, dataset: str, tool: str) -> list:
    return sorted(glob.glob(os.path.join(folder, f"{dataset}-{tool}-*.h5ad")))


def clear_outputs(out_dir: str, dataset: str, tool: str) -> None:
    """Delete every label file of (dataset, tool) in this label run (the previous run with the
    same settings), including the portraits/ folder older versions wrote."""
    for folder in (out_dir, os.path.join(out_dir, "portraits")):
        for f in glob.glob(os.path.join(folder, f"{dataset}-{tool}-*")):
            os.remove(f)


def run(dataset: str, tool: str, output: str = OUTPUT, domain_run: str | None = None,
        fit_run: str | None = None, **cfg) -> dict:
    """For every fit file of (dataset, tool) in one fit run; replaces that pair's previous
    outputs in the label run folder (named after the settings, see run_name)."""
    config = LabelConfig(**cfg)
    if tool not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, got {tool!r}")
    domain_run = resolve_domain_run(output, dataset, domain_run)
    fit_run = resolve_fit_run(output, dataset, domain_run, fit_run)
    in_dir = fit_dir(output, dataset, domain_run, fit_run)
    label_run = run_name(asdict(config))
    out_dir = label_dir(output, dataset, domain_run, fit_run, label_run)
    files = _fit_files(in_dir, dataset, tool)
    if not files:
        raise FileNotFoundError(f"no fit file in {in_dir} for {dataset}/{tool} --- run "
                                f"python lineage_fit.py --dataset {dataset} --tool {tool} first")
    fits = [ad.read_h5ad(f) for f in files]
    for f in fits:                                   # validate everything before deleting
        config.check_n_perm(int(f.uns["lineage_fit"]["n_perm"]), str(f.uns["lineage_fit"]["code"]))
    if config.pvalue == "gene":
        low = sorted({int(f.uns["lineage_fit"]["n_perm"]) for f in fits
                      if int(f.uns["lineage_fit"]["n_perm"]) < GENE_MODE_MIN_B})
        if low:
            warnings.warn(f"--pvalue gene with B = {low}: the smallest p-value is "
                          f"{1.0 / (1 + low[0]):.3g}, so after Simes and BH few genes can pass. "
                          f"Refit with --n-perm >= {GENE_MODE_MIN_B} or use --pvalue binned")
    clear_outputs(out_dir, dataset, tool)
    write_config(out_dir, stage="gene_labels", run=label_run, dataset=dataset,
                 domain_run=domain_run, fit_run=fit_run, config=asdict(config))

    timestamp = datetime.now().isoformat(timespec="seconds")
    rows, det_rows = {}, []
    for fit in fits:
        res = label_lineage(fit, config, timestamp)
        write_lineage(res, fit, config, out_dir)
        r = res["row"]
        rows[r["code"]] = r
        det_rows += res["det_rows"]
        counts = ", ".join(f"{c} {r[f'n_{c}']}" for c in CATEGORIES if r[f"n_{c}"])
        floors = "/".join(str(r[f"n_at_floor_{m}"]) for m in MODALITIES)
        print(f"{r['lineage']}: screened {r['n_screened_genes']} of {r['n_tested_genes']} tested "
              f"genes ({counts}); smallest attainable p {r['p_floor']:.3g}, axes at it E/P/D "
              f"{floors}")

    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(list(rows.values())), dataset, tool,
                TABLE_COLUMNS)
    write_table(os.path.join(out_dir, DETECTION_TABLE), pd.DataFrame(det_rows), dataset, tool,
                DETECTION_COLUMNS)
    print(f"wrote {out_dir} ({len(rows)} lineages for {dataset}/{tool})")
    return rows


if __name__ == "__main__":
    d = LabelConfig()
    p = argparse.ArgumentParser(description="S3b gene-level dynamicity screen")
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--tool", type=str, required=True, choices=TOOLS)
    p.add_argument("--output", type=str, default=OUTPUT,
                   help=f"output root holding the dataset folders (default: {OUTPUT})")
    p.add_argument("--domain-run", type=str, default=None,
                   help="lineage domain run folder (default: the only one there is)")
    p.add_argument("--fit-run", type=str, default=None,
                   help="fit run as <engine>/<name>, e.g. mgcv/perm1000_... (default: the only one)")
    p.add_argument("--alpha", type=float, default=d.alpha,
                   help=f"FDR level of the screen (and Holm level with --confirm holm) "
                        f"(default: {d.alpha})")
    p.add_argument("--min-detect", type=float, default=d.min_detect,
                   help=f"weighted detection needed to test an axis (default: {d.min_detect})")
    p.add_argument("--pvalue", default=d.pvalue, choices=PVALUE_MODES,
                   help="binned: null pooled within detection bins; gene: each axis against its "
                        f"own B nulls (needs B >= {GENE_MODE_MIN_B}) (default: {d.pvalue})")
    p.add_argument("--n-bins", type=int, default=d.n_bins,
                   help=f"detection bins per modality with --pvalue binned; 1 = one pool "
                        f"(default: {d.n_bins})")
    p.add_argument("--confirm", default=d.confirm, choices=CONFIRM_MODES,
                   help="per-axis Holm within screened genes; needed only for portraits.py "
                        f"--flatten (default: {d.confirm})")
    a = p.parse_args()
    cfg = dict(alpha=a.alpha, min_detect=a.min_detect, pvalue=a.pvalue, n_bins=a.n_bins,
               confirm=a.confirm)
    try:
        run(a.dataset, a.tool, output=a.output, domain_run=a.domain_run, fit_run=a.fit_run, **cfg)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
