from __future__ import annotations

import argparse
import glob
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd

import utils
from lineage import OUTPUT, TOOLS
from lineage_fit import DEGREE, MODALITIES, remove, write_table

DETECTION_BINS = 10
CATEGORIES = ("none", "E", "P", "D", "EP", "ED", "PD", "EPD")
SYMBOL = {"dynamic": "+", "flat": "-", "untested": ".", "n/a": "x"}
TABLE = "gene_labels.tsv"
DETECTION_TABLE = "gene_labels_detection.tsv"
TABLE_COLUMNS = (["code", "dataset", "tool", "lineage", "status", "reasons", "n_genes"]
                 + [f"n_{c}" for c in CATEGORIES]
                 + [f"n_{c}_complete" for c in CATEGORIES]
                 + ["n_non_dynamic", "n_screened_unconfirmed"]
                 + [f"n_tested_{m}" for m in MODALITIES]
                 + [f"n_edge_{m}" for m in MODALITIES]
                 + [f"s_{m}" for m in MODALITIES]
                 + ["portraits", "alpha", "min_detect", "n_grid", "n_perm", "fit_timestamp",
                    "timestamp"])
DETECTION_COLUMNS = ["code", "dataset", "tool", "lineage", "category", "modality", "n_genes",
                     "detect_median", "detect_q25", "detect_q75", "frac_tested", "frac_na"]


@dataclass
class LabelConfig:
    alpha: float = 0.05
    min_detect: float = 0.05
    n_grid: int = 100

    def __post_init__(self):
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not 0.0 <= self.min_detect <= 1.0:
            raise ValueError(f"min_detect must be in [0, 1], got {self.min_detect}")
        if int(self.n_grid) < 2:
            raise ValueError(f"n_grid must be >= 2, got {self.n_grid}")

    def check_n_perm(self, n_perm: int, source: str) -> None:
        if n_perm * self.alpha < 1.0 - 1e-9:
            raise ValueError(f"{source}: n_perm = {n_perm} is below 1/alpha = {1.0 / self.alpha:g} "
                             f"(alpha = {self.alpha}): the smallest permutation p-value could "
                             f"not reach alpha")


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


def axis_pvalues(fit: ad.AnnData, tested: np.ndarray) -> np.ndarray:
    """(G, 3) permutation p-values; NaN where the axis is not tested."""
    p = np.full(tested.shape, np.nan)
    for j, m in enumerate(MODALITIES):
        idx = np.flatnonzero(tested[:, j])
        if idx.size:
            F = fit.obs[f"F_{m}"].to_numpy(dtype=np.float64)[idx]
            F_null = np.asarray(fit.obsm[f"F_null_{m}"], dtype=np.float64)[idx].T     # (B, m)
            det = fit.obs[f"detect_{m}"].to_numpy(dtype=np.float64)[idx]
            p[idx, j] = utils.permutation_pvalues(F, F_null, det, DETECTION_BINS)
    return p


def label_genes(p: np.ndarray, tested: np.ndarray, applicable: np.ndarray, alpha: float) -> dict:
    """Screen (Simes + BH) and confirm (Holm); per-axis states and per-gene labels."""
    G = p.shape[0]
    has = tested.any(1)
    p_screen = simes(p, tested)
    q_screen = np.full(G, np.nan)
    if has.any():
        q_screen[has] = utils.bh(p_screen[has])
    screened = has & (np.nan_to_num(q_screen, nan=1.0) < alpha)
    dynamic = holm(p, tested, alpha) & screened[:, None]
    state = np.where(~applicable, "n/a",
                     np.where(~tested, "untested", np.where(dynamic, "dynamic", "flat")))
    names = np.array(MODALITIES)
    category = np.array(["".join(names[row]) or "none" for row in dynamic], dtype=object)
    pattern = np.array(["".join(f"{m}{SYMBOL[s]}" for m, s in zip(MODALITIES, row))
                        for row in state], dtype=object)
    return dict(p_screen=p_screen, q_screen=q_screen, screened=screened, dynamic=dynamic,
                state=state, category=category, n_dynamic=dynamic.sum(1), pattern=pattern,
                complete=(tested | ~applicable).all(1))


def fitted_curves(fit: ad.AnnData, u: np.ndarray) -> np.ndarray:
    """(G, len(u), 3) curves rebuilt from the coefficients, before any flattening."""
    meta = fit.uns["lineage_fit"]
    K = int(meta["K"])
    Bg = utils.bspline_basis(u, np.asarray(meta["knots"], dtype=np.float64), DEGREE).toarray()
    coef = np.asarray(fit.X, dtype=np.float64).reshape(fit.n_obs, len(MODALITIES), K)
    return np.einsum("pk,gmk->gpm", Bg, coef)


def modality_scales(amplitude: np.ndarray, tested: np.ndarray) -> tuple[np.ndarray, list]:
    """s_m = median amplitude over tested axes of m, and the modalities left undefined."""
    scale = np.full(len(MODALITIES), np.nan)
    missing = []
    for j, m in enumerate(MODALITIES):
        if tested[:, j].any():
            scale[j] = float(np.median(amplitude[tested[:, j], j]))
        if not (np.isfinite(scale[j]) and scale[j] > 0):
            missing.append(m)
    return scale, missing


def label_lineage(fit: ad.AnnData, cfg: LabelConfig, timestamp: str) -> dict:
    """Labeling for one fit file. Returns the label table, portraits (or None) and report rows."""
    meta = fit.uns["lineage_fit"]
    cfg.check_n_perm(int(meta["n_perm"]), str(meta["code"]))
    obs = fit.obs
    detect = np.column_stack([obs[f"detect_{m}"].to_numpy(dtype=np.float64) for m in MODALITIES])
    has_link = obs["has_enhancer_link"].to_numpy(dtype=bool)
    applicable = np.ones_like(detect, dtype=bool)
    applicable[:, MODALITIES.index("D")] = has_link
    tested = applicable & (detect >= cfg.min_detect)

    p = axis_pvalues(fit, tested)
    lab = label_genes(p, tested, applicable, cfg.alpha)

    u = utils.u_grid(float(meta["q_lo"]), float(meta["q_hi"]), cfg.n_grid)
    curves = fitted_curves(fit, u)
    amplitude = curves.max(1) - curves.min(1)                                   # (G, 3)
    scale, missing = modality_scales(amplitude, tested)

    table = pd.DataFrame(index=obs.index.copy())
    for j, m in enumerate(MODALITIES):
        table[f"detect_{m}"] = detect[:, j]
        table[f"state_{m}"] = lab["state"][:, j]
        table[f"p_{m}"] = p[:, j]
        table[f"amplitude_{m}"] = amplitude[:, j]
        table[f"mean_{m}"] = obs[f"mean_{m}"].to_numpy(dtype=np.float64)
        table[f"lam_edge_{m}"] = obs[f"lam_edge_{m}"].to_numpy(dtype=bool)
    table["p_screen"] = lab["p_screen"]
    table["q_screen"] = lab["q_screen"]
    table["screened"] = lab["screened"]
    table["category"] = pd.Categorical(lab["category"], categories=list(CATEGORIES))
    table["n_dynamic"] = lab["n_dynamic"]
    table["pattern"] = lab["pattern"]
    table["complete"] = lab["complete"]
    table["has_enhancer_link"] = has_link

    reasons = [f"modality scale s_{m} undefined (no tested {m} axis or zero median amplitude); "
               f"portraits skipped" for m in missing]
    dyn = lab["n_dynamic"] >= 1
    portraits = None
    if not missing:
        portraits = curves[dyn].copy()
        for j, m in enumerate(MODALITIES):
            flat = ~lab["dynamic"][dyn, j]
            portraits[flat, :, j] = table[f"mean_{m}"].to_numpy()[dyn][flat][:, None]
            portraits[:, :, j] /= scale[j]

    cat = table["category"].astype(str).to_numpy()
    row = dict(code=meta["code"], dataset=meta["dataset"], tool=meta["tool"],
               lineage=meta["lineage"], status="labelled", reasons="; ".join(reasons),
               n_genes=int(fit.n_obs), n_non_dynamic=int((~dyn).sum()),
               n_screened_unconfirmed=int((lab["screened"] & ~dyn).sum()),
               portraits=portraits is not None, alpha=cfg.alpha, min_detect=cfg.min_detect,
               n_grid=cfg.n_grid, n_perm=int(meta["n_perm"]), fit_timestamp=meta["timestamp"],
               timestamp=timestamp)
    for c in CATEGORIES:
        row[f"n_{c}"] = int((cat == c).sum())
        row[f"n_{c}_complete"] = int(((cat == c) & lab["complete"]).sum())
    for j, m in enumerate(MODALITIES):
        row[f"n_tested_{m}"] = int(tested[:, j].sum())
        row[f"n_edge_{m}"] = int((table[f"lam_edge_{m}"].to_numpy() & tested[:, j]).sum())
        row[f"s_{m}"] = float(scale[j])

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
    return dict(table=table, portraits=portraits, dynamic_mask=dyn, u=u, scale=scale,
                reasons=reasons, row=row, det_rows=det_rows)


def label_paths(output: str, dataset: str, code: str) -> dict:
    base = os.path.join(output, dataset)
    return dict(labels=os.path.join(base, "gene_labels", f"{code}.h5ad"),
                non_dynamic=os.path.join(base, "gene_labels", f"{code}_non_dynamic.tsv"),
                portraits=os.path.join(base, "portraits", f"{code}.h5ad"))


def write_lineage(res: dict, fit: ad.AnnData, cfg: LabelConfig, output: str) -> None:
    meta = fit.uns["lineage_fit"]
    paths = label_paths(output, str(meta["dataset"]), str(meta["code"]))
    os.makedirs(os.path.dirname(paths["labels"]), exist_ok=True)
    ids = dict(code=meta["code"], dataset=meta["dataset"], tool=meta["tool"],
               lineage=meta["lineage"], fit_timestamp=meta["timestamp"],
               timestamp=res["row"]["timestamp"])

    lab = ad.AnnData(obs=res["table"])
    lab.uns["gene_labels"] = dict(**ids, config=asdict(cfg), n_perm=int(meta["n_perm"]),
                                  modality_scale=np.asarray(res["scale"], dtype=np.float64),
                                  portraits=res["portraits"] is not None,
                                  reasons="; ".join(res["reasons"]), modalities=list(MODALITIES))
    lab.write_h5ad(paths["labels"], compression="gzip")

    t = res["table"]
    nd = t.loc[t["n_dynamic"] == 0, [f"{k}_{m}" for m in MODALITIES for k in ("detect", "state")]
               + ["screened", "pattern", "complete"]]
    nd.to_csv(paths["non_dynamic"], sep="\t", index_label="gene")

    if res["portraits"] is None:
        remove(paths["portraits"])
        print(f"{meta['lineage']}: no portraits: {'; '.join(res['reasons'])}")
        return
    P = len(res["u"])
    var = pd.DataFrame(dict(modality=np.repeat(MODALITIES, P), u=np.tile(res["u"], 3)),
                       index=[f"{m}_{i:03d}" for m in MODALITIES for i in range(P)])
    X = res["portraits"].transpose(0, 2, 1).reshape(-1, 3 * P).astype(np.float32)
    por = ad.AnnData(X=X, obs=t.loc[res["dynamic_mask"]].copy(), var=var)
    por.layers["fitted"] = X.copy()
    por.uns.update(**ids, u_grid=np.asarray(res["u"]), modalities=list(MODALITIES),
                   modality_scale=np.asarray(res["scale"], dtype=np.float64), source="gene_labels")
    os.makedirs(os.path.dirname(paths["portraits"]), exist_ok=True)
    por.write_h5ad(paths["portraits"], compression="gzip")


def _fit_files(output: str, dataset: str, tool: str) -> list:
    return sorted(glob.glob(os.path.join(output, dataset, "lineage_fit", f"{dataset}-{tool}-*.h5ad")))


OUTPUT_FOLDERS = ("gene_labels", "portraits")


def _label_files(output: str, dataset: str, tool: str) -> list:
    """Label and portrait files of (dataset, tool), whether or not a fit file backs them."""
    base = os.path.join(output, dataset)
    return sorted(f for folder in OUTPUT_FOLDERS
                  for f in glob.glob(os.path.join(base, folder, f"{dataset}-{tool}-*")))


def clear_outputs(output: str, dataset: str, tool: str) -> None:
    """Delete every label and portrait file of (dataset, tool): the previous run."""
    for f in _label_files(output, dataset, tool):
        os.remove(f)


def run(dataset: str, tool: str, output: str = OUTPUT, **cfg) -> dict:
    """For every fit file of (dataset, tool); replaces that pair's previous outputs."""
    config = LabelConfig(**cfg)
    if tool not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, got {tool!r}")
    files = _fit_files(output, dataset, tool)
    if not files:
        clear_outputs(output, dataset, tool)       
        for name, cols in ((TABLE, TABLE_COLUMNS), (DETECTION_TABLE, DETECTION_COLUMNS)):
            if os.path.exists(os.path.join(output, name)):
                write_table(os.path.join(output, name), pd.DataFrame(columns=cols), dataset,
                            tool, cols)
        raise FileNotFoundError(f"no fit file in {os.path.join(output, dataset, 'lineage_fit')} "
                                f"for {dataset}/{tool} --- run python lineage_fit.py "
                                f"--dataset {dataset} --tool {tool} first")
    fits = [ad.read_h5ad(f) for f in files]
    for f in fits:                                   # validate everything before deleting
        config.check_n_perm(int(f.uns["lineage_fit"]["n_perm"]), str(f.uns["lineage_fit"]["code"]))
    clear_outputs(output, dataset, tool)

    timestamp = datetime.now().isoformat(timespec="seconds")
    rows, det_rows = {}, []
    for fit in fits:
        res = label_lineage(fit, config, timestamp)
        write_lineage(res, fit, config, output)
        r = res["row"]
        rows[r["code"]] = r
        det_rows += res["det_rows"]
        counts = ", ".join(f"{c} {r[f'n_{c}']}" for c in CATEGORIES)
        print(f"{r['lineage']}: {counts}; screened but unconfirmed "
              f"{r['n_screened_unconfirmed']}")

    write_table(os.path.join(output, TABLE), pd.DataFrame(list(rows.values())), dataset, tool,
                TABLE_COLUMNS)
    write_table(os.path.join(output, DETECTION_TABLE), pd.DataFrame(det_rows), dataset, tool,
                DETECTION_COLUMNS)
    print(f"updated {os.path.join(output, TABLE)} and {DETECTION_TABLE} "
          f"({len(rows)} lineages for {dataset}/{tool})")
    return rows


if __name__ == "__main__":
    d = LabelConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default=None,
                   help="dataset folder under output/ (default: every dataset with fit files)")
    p.add_argument("--tool", type=str, default=None, choices=TOOLS,
                   help="trajectory-inference tool (default: every tool with fit files)")
    p.add_argument("--output", type=str, default=OUTPUT,
                   help=f"output root holding the dataset folders (default: {OUTPUT})")
    p.add_argument("--alpha", type=float, default=d.alpha,
                   help=f"FDR level of the screen and Holm level of the confirmation (default: {d.alpha})")
    p.add_argument("--min-detect", type=float, default=d.min_detect,
                   help=f"weighted detection needed to test an axis (default: {d.min_detect})")
    p.add_argument("--n-grid", type=int, default=d.n_grid,
                   help=f"grid points for amplitude and portraits (default: {d.n_grid})")
    a = p.parse_args()
    cfg = dict(alpha=a.alpha, min_detect=a.min_detect, n_grid=a.n_grid)
    try:
        LabelConfig(**cfg)
    except ValueError as e:
        sys.exit(f"error: {e}")
    try:
        run(a.dataset, a.tool, output=a.output, **cfg)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")

    
    
