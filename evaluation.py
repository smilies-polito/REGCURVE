"""
S7 + S8 -- descriptors and evaluation of one cluster run.

Per set (one lineage, one dimension):
    dynamic axes  BH per lineage and modality over all genes with that axis tested, q < axis_alpha
    descriptors   for each dynamic axis of each gene: direction, u at the largest change, u at half
                  change, width 10-90%, return (about 0 sustained, about 1 transient), the order of
                  half-change events with ties within order_tol, and the paired lag of each
                  chromatin axis against E (negative: chromatin changes earlier)
    clusters      size, medoid, share of genes in the majority direction, median u*, u_half, width
                  and return per dynamic axis, most frequent event order, median paired lag with a
                  bootstrap interval, phase shifts (elastic), and a rule-based descriptive name
    stability     re-clustering of gene subsamples on the stored distance (Stability)
    figures       choice of k, distance heatmap, clusters in 3D (3d sets), timing, stability

Outputs: <output>/<dataset>/evaluation/<...>/<cluster run>/<evaluation run>/
    <set>_genes.tsv, <set>_clusters.tsv, figures/<set>/*, evaluation.tsv, config.json

    python evaluation.py --dataset share_seq --tool palantir
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import runs
import utils
from gene_labels import axis_qvalues
from lineage import fmt, write_config
from lineage_fit import write_table

STAGE = "evaluation"
TABLE = "evaluation.tsv"
TABLE_COLUMNS = ["code", "set", "dataset", "tool", "dim", "n_genes", "k", "silhouette",
                 "stability_mean_ari", "stability_sd_ari", "timestamp"]
EXPRESSION = "E"
CHROMATIN_NAME_AXIS = "D"


# ================================================================ descriptors (S7)
def event_order(u_half: dict, modalities, order_tol: float = 0.02) -> str:
    """Axes by increasing u_half, e.g. "D<E=P". Consecutive axes closer than order_tol are tied
    (so ties chain); tied axes are written in the order of `modalities`."""
    modalities = list(modalities)
    timed = sorted((m for m in modalities if np.isfinite(u_half[m])), key=lambda m: u_half[m])
    groups, previous = [], None
    for m in timed:
        if groups and u_half[m] - previous < order_tol:
            groups[-1].append(m)
        else:
            groups.append([m])
        previous = u_half[m]
    return "<".join("=".join(sorted(g, key=modalities.index)) for g in groups)


@dataclass
class TimingDescriptors:
    """Between-gene timing in u (TI-clock invariant). NaN for axes that are not dynamic.

    return_m[m] = (f(u*) - f(u_end)) / (f(u*) - f(u_start)), with u* the largest change."""
    u_peak: dict
    u_half: dict
    width: dict
    direction: dict
    return_m: dict
    order: str

    @classmethod
    def from_curve(cls, u, curve, modalities, dynamic=None,
                   order_tol: float = 0.02) -> "TimingDescriptors":
        u = np.asarray(u, dtype=np.float64)
        curve = np.asarray(curve, dtype=np.float64)
        dynamic = (True,) * len(modalities) if dynamic is None else tuple(bool(d) for d in dynamic)
        peak, half, width, direction, back = {}, {}, {}, {}, {}
        for j, m in enumerate(modalities):
            f = curve[:, j]
            if not dynamic[j] or not np.all(np.isfinite(f)):
                peak[m] = half[m] = width[m] = direction[m] = back[m] = np.nan
                continue
            d = f - f[0]
            i_star = int(np.argmax(np.abs(d)))
            delta = d[i_star]
            if delta == 0:
                peak[m] = half[m] = width[m] = direction[m] = back[m] = np.nan
                continue
            y = d[: i_star + 1] / delta                      # 0 at start, 1 at the extreme
            uu = u[: i_star + 1]
            peak[m] = float(u[i_star])
            half[m] = utils.first_crossing(uu, y, 0.5)
            width[m] = utils.first_crossing(uu, y, 0.9) - utils.first_crossing(uu, y, 0.1)
            direction[m] = float(np.sign(delta))
            back[m] = float((f[i_star] - f[-1]) / delta)
        return cls(peak, half, width, direction, back, event_order(half, modalities, order_tol))

    def to_dict(self) -> dict:
        out = {}
        for name, values in (("u_peak", self.u_peak), ("u_half", self.u_half), ("width", self.width),
                             ("direction", self.direction), ("return", self.return_m)):
            for m, v in values.items():
                out[f"{name}_{m}"] = v
        for m, v in self.u_half.items():
            if m != EXPRESSION and EXPRESSION in self.u_half:
                out[f"lag_{m}"] = v - self.u_half[EXPRESSION]
        out["order"] = self.order
        return out


def dynamic_axes(genes, modalities, q: pd.DataFrame, alpha: float = 0.05) -> np.ndarray:
    """(G, M) boolean: q_<axis> < alpha for the genes of a set (NaN q: not dynamic)."""
    table = q.reindex(pd.Index(genes))
    return np.column_stack([table[f"q_{m}"].to_numpy(dtype=float) < alpha for m in modalities])


def timing_table(s: dict, dynamic, order_tol: float = 0.02) -> pd.DataFrame:
    mods = s["modalities"]
    return pd.DataFrame([TimingDescriptors.from_curve(s["u"], s["F"][i], mods, dynamic[i],
                                                      order_tol).to_dict()
                         for i in range(len(s["genes"]))], index=s["genes"])


# ================================================================== checks (S8)
class Stability:
    def __init__(self, n_boot: int = 50, frac: float = 0.8, seed: int = 0):
        self.n_boot, self.frac, self.seed = n_boot, frac, seed

    def run(self, D, labels, method, param, lineage: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
        """Re-cluster subsamples with the run's technique (clustering.ClusteringMethod) at `param`."""
        rng = np.random.default_rng(self.seed)
        D, labels = np.asarray(D), np.asarray(labels)
        G = len(labels)
        m = max(3, int(round(self.frac * G)))
        aris, jac = [], {c: [] for c in np.unique(labels)}
        for _ in range(self.n_boot):
            idx = np.sort(rng.choice(G, size=m, replace=False))
            sub = method.labels(D[np.ix_(idx, idx)], param, seed=self.seed)
            ref = labels[idx]
            aris.append(adjusted_rand_score(ref, sub))
            for c in jac:
                A = ref == c
                if A.any():
                    jac[c].append(max(np.sum(A & (sub == s)) / np.sum(A | (sub == s))
                                      for s in np.unique(sub)))
        summary = pd.DataFrame([dict(lineage=lineage, method=method.name, n_boot=self.n_boot,
                                     frac=self.frac, mean_ari=float(np.mean(aris)),
                                     sd_ari=float(np.std(aris)))])
        per_cluster = pd.DataFrame([dict(lineage=lineage, cluster=int(c), size=int(np.sum(labels == c)),
                                         mean_jaccard=float(np.mean(v)) if v else np.nan)
                                    for c, v in jac.items()])
        return summary, per_cluster


# ========================================================== cluster annotation
def _finite(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _median(x) -> float:
    x = _finite(x)
    return float(np.median(x)) if x.size else np.nan


def _majority(values) -> tuple:
    values = [v for v in values if v != ""]
    if not values:
        return "", np.nan
    names, counts = np.unique(values, return_counts=True)
    i = int(np.argmax(counts))
    return str(names[i]), float(counts[i] / len(values))


def gene_classes(timing: pd.DataFrame, modalities, order_tol: float = 0.02,
                 return_threshold: float = 0.5) -> pd.DataFrame:
    """Direction, shape and timing class of every gene, from E and D. Sets without D have no
    direction or timing class ("n/a") and take shape from E; classes are empty when a needed axis
    is not dynamic."""
    has_d = CHROMATIN_NAME_AXIS in modalities
    axes = [EXPRESSION, CHROMATIN_NAME_AXIS] if has_d else [EXPRESSION]
    returns = timing[[f"return_{m}" for m in axes]].to_numpy(dtype=float)
    de = timing[f"direction_{EXPRESSION}"].to_numpy(dtype=float)
    dd = timing[f"direction_{CHROMATIN_NAME_AXIS}"].to_numpy(dtype=float) if has_d else None
    lag = timing[f"lag_{CHROMATIN_NAME_AXIS}"].to_numpy(dtype=float) if has_d else None
    direction, shape, order = [], [], []
    for i in range(len(timing)):
        r = _finite(returns[i])
        shape.append("" if not r.size else "transient" if r.max() >= return_threshold else "sustained")
        if not has_d:
            direction.append("n/a")
            order.append("n/a")
            continue
        direction.append("" if not (np.isfinite(de[i]) and np.isfinite(dd[i]))
                         else "concordant" if de[i] == dd[i] else "discordant")
        order.append("" if not np.isfinite(lag[i]) else "chromatin-leading" if lag[i] <= -order_tol
                     else "expression-leading" if lag[i] >= order_tol else "synchronous")
    return pd.DataFrame(dict(direction_class=direction, shape_class=shape, timing_class=order),
                        index=timing.index)


def cluster_name(classes: pd.DataFrame, min_agreement: float = 0.7) -> dict:
    """The name of a cluster and its parts; a feature below min_agreement is "mixed"."""
    out, parts = {}, []
    for column in ("direction_class", "shape_class", "timing_class"):
        value, share = _majority(classes[column].tolist())
        value = value if value and share >= min_agreement else "mixed"
        key = column.replace("_class", "")
        out[key], out[f"{key}_share"] = value, share
        if value != "n/a":
            parts.append(value)
    out["name"] = ", ".join(parts)
    return out


def bootstrap_median(x, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple:
    x = _finite(x)
    if not x.size:
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(x.size, size=(int(n_boot), x.size))
    medians = np.median(x[idx], axis=1)
    tail = 100.0 * (1.0 - level) / 2.0
    return float(np.percentile(medians, tail)), float(np.percentile(medians, 100.0 - tail))


def cluster_summary(s: dict, labels, medoids, timing: pd.DataFrame, config=None,
                    phase_shift=None) -> pd.DataFrame:
    config = config or EvalConfig()
    labels = np.asarray(labels)
    mods = s["modalities"]
    classes = gene_classes(timing, mods, config.order_tol, config.return_threshold)
    rows = []
    for c in sorted(np.unique(labels)):
        sel = labels == c
        sub = timing.loc[sel]
        r = dict(cluster=int(c), size=int(sel.sum()), medoid=medoids[int(c)])
        r.update(cluster_name(classes.loc[sel], config.min_agreement))
        for m in mods:
            direction = _finite(sub[f"direction_{m}"])
            r[f"n_dynamic_{m}"] = int(direction.size)
            r[f"direction_majority_{m}"] = ("" if not direction.size else
                                            "up" if np.mean(direction > 0) >= 0.5 else "down")
            r[f"direction_share_{m}"] = (float(max(np.mean(direction > 0), np.mean(direction < 0)))
                                         if direction.size else np.nan)
            for name in ("u_peak", "u_half", "width", "return"):
                r[f"median_{name}_{m}"] = _median(sub[f"{name}_{m}"])
        r["top_order"], r["top_order_frac"] = _majority(sub["order"].fillna("").astype(str).tolist())
        for m in mods:
            if m == EXPRESSION:
                continue
            lag = sub[f"lag_{m}"].to_numpy(dtype=float)
            r[f"n_lag_{m}"] = int(np.isfinite(lag).sum())
            r[f"median_lag_{m}"] = _median(lag)
            r[f"lag_{m}_ci_low"], r[f"lag_{m}_ci_high"] = bootstrap_median(
                lag, config.n_lag_boot, config.seed + int(c))
        if phase_shift is not None:
            shift = _finite(np.asarray(phase_shift, dtype=float)[sel])
            r["median_phase_shift"] = float(np.median(shift)) if shift.size else np.nan
            r["phase_shift_q25"] = float(np.percentile(shift, 25)) if shift.size else np.nan
            r["phase_shift_q75"] = float(np.percentile(shift, 75)) if shift.size else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ====================================================================== run
@dataclass
class EvalConfig:
    n_boot: int = 50
    frac: float = 0.8
    seed: int = 0
    axis_alpha: float = 0.05          # dynamic axis: per-axis BH q below this
    order_tol: float = 0.02           # u_half closer than this: tied / synchronous
    min_agreement: float = 0.7        # share of genes for a feature to enter the cluster name
    return_threshold: float = 0.5     # gene called transient at or above this return
    n_lag_boot: int = 1000            # bootstrap samples of the median paired lag

    def __post_init__(self):
        if int(self.n_boot) < 1 or not 0 < float(self.frac) < 1:
            raise ValueError("need n_boot >= 1 and 0 < frac < 1")
        if not 0 < float(self.axis_alpha) <= 1 or float(self.order_tol) < 0:
            raise ValueError("need 0 < axis_alpha <= 1 and order_tol >= 0")
        if not 0.5 <= float(self.min_agreement) <= 1 or not 0 < float(self.return_threshold) <= 1:
            raise ValueError("need 0.5 <= min_agreement <= 1 and 0 < return_threshold <= 1")
        if int(self.n_lag_boot) < 1:
            raise ValueError("need n_lag_boot >= 1")


def run_name(c: EvalConfig) -> str:
    """e.g. boot50_frac0.8_axisq0.05_tol0.02_agree0.7_ret0.5_lagboot1000_seed0."""
    return (f"boot{int(c.n_boot)}_frac{fmt(float(c.frac))}_axisq{fmt(float(c.axis_alpha))}"
            f"_tol{fmt(float(c.order_tol))}_agree{fmt(float(c.min_agreement))}"
            f"_ret{fmt(float(c.return_threshold))}_lagboot{int(c.n_lag_boot)}_seed{int(c.seed)}")


def run(dataset: str, tool: str, output: str, given: dict, lineages=None, figures: bool = True,
        mds: bool = False, **cfg) -> dict:
    import clustering as cl
    from distances import load_distance
    from portraits import load_set

    config = EvalConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "cluster_run", given)
    label_dir = runs.stage_dir(output, dataset, "gene_labels", chain[:3])
    por_dir = runs.stage_dir(output, dataset, "portraits", chain[:4])
    dist_dir = runs.stage_dir(output, dataset, "distances", chain[:5])
    clu_dir = runs.stage_dir(output, dataset, "clusters", chain)
    dcfg, ccfg = (runs.read_config(d) for d in (dist_dir, clu_dir))
    dname = dcfg["config"]["distance"]
    euclidean = bool(dcfg["distance"]["is_euclidean"])
    clu_config = cl.config_from_settings(ccfg["config"])
    method = cl.make_method(clu_config, euclidean)
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = runs.set_files(clu_dir, dataset, tool, codes)
    if not files:
        raise FileNotFoundError(f"no cluster file in {clu_dir} for {dataset}/{tool}")
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=asdict(config))
    timestamp = datetime.now().isoformat(timespec="seconds")
    rows, axis_q = [], {}
    for f in files:
        sid = os.path.basename(f)[:-len(".h5ad")]
        code, dim = runs.split_set(sid)
        s = load_set(os.path.join(por_dir, f"{sid}.h5ad"))
        D, dgenes = load_distance(os.path.join(dist_dir, f"{sid}.npz"))
        c = cl.load_clusters(f)
        if not (s["genes"].equals(dgenes) and dgenes.equals(c["genes"])):
            raise ValueError(f"{sid}: genes differ between portraits, distances and clusters")
        if code not in axis_q:
            axis_q[code] = axis_qvalues(ad.read_h5ad(os.path.join(label_dir, f"{code}.h5ad")).obs)
        labels, mods, lin = c["labels"], s["modalities"], f"{code} {dim}"
        sil = float(c["scores"].loc[c["scores"][c["param_name"]] == c["param"], "silhouette"].iloc[0])
        row = dict(code=code, set=sid, dataset=dataset, tool=tool, dim=dim, n_genes=len(labels),
                   k=c["k"], silhouette=sil, timestamp=timestamp)
        dynamic = dynamic_axes(s["genes"], mods, axis_q[code], config.axis_alpha)
        timing = timing_table(s, dynamic, config.order_tol)
        q_columns = axis_q[code].reindex(s["genes"])[[f"q_{m}" for m in mods]]
        classes = gene_classes(timing, mods, config.order_tol, config.return_threshold)
        genes_tab = s["obs"].join(q_columns).join(timing).join(classes)
        genes_tab.insert(0, "cluster", labels)
        phase = c["obs"]["phase_shift"].to_numpy(dtype=float) if "phase_shift" in c["obs"] else None
        if phase is not None:
            genes_tab["phase_shift"] = phase
        clus_tab = cluster_summary(s, labels, c["medoids"], timing, config, phase)
        stab, stab_cl = Stability(config.n_boot, config.frac, config.seed).run(
            D, labels, method, c["param"], lin)
        row.update(stability_mean_ari=float(stab.mean_ari.iloc[0]),
                   stability_sd_ari=float(stab.sd_ari.iloc[0]))
        clus_tab = clus_tab.merge(stab_cl[["cluster", "mean_jaccard"]], on="cluster", how="left")

        os.makedirs(out_dir, exist_ok=True)
        genes_tab.to_csv(os.path.join(out_dir, f"{sid}_genes.tsv"), sep="\t", index_label="gene")
        clus_tab.to_csv(os.path.join(out_dir, f"{sid}_clusters.tsv"), sep="\t", index=False)
        if figures:
            _figures(os.path.join(out_dir, "figures", sid), s, D, c, timing, row, stab_cl, dname, mds,
                     config.seed)
        rows.append(row)
        print(f"{sid}: k {c['k']}, stability ARI {row['stability_mean_ari']:.2f}; dynamic axes "
              + ", ".join(f"{m} {int(dynamic[:, j].sum())}" for j, m in enumerate(mods)))
    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(rows), dataset, tool, TABLE_COLUMNS,
                codes=None if codes is None else list(codes))
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, rows=rows)


def _figures(fdir, s, D, c, timing, row, stab_cl, dname, mds, seed):
    import matplotlib
    matplotlib.use("Agg")
    import plotting
    labels = c["labels"]
    pal = plotting.cluster_palette(sorted(np.unique(labels)))
    title = f"{s['uns'].get('lineage', '')} {s['uns'].get('dim', '')}"
    plotting.save(plotting.plot_k_selection(c["scores"], c["param"], c["param_name"],
                                            title=f"{title}: {c['method']}, choice of {c['param_name']}"),
                  os.path.join(fdir, "k_selection"))
    plotting.save(plotting.plot_distance_heatmap(D, labels, pal, Z=c["linkage"],
                                                 title=f"{title}: {dname} distance"),
                  os.path.join(fdir, "distance_heatmap"))
    if len(s["modalities"]) == 3:
        plotting.save(plotting.plot_clusters_3d(s["X"], s["genes"], labels, c["medoids"], s["u"], pal,
                                                title=f"{title}: clusters (normalized portraits)",
                                                seed=seed),
                      os.path.join(fdir, "clusters_3d"))
    plotting.save(plotting.plot_timing(timing, labels, pal, modalities=tuple(s["modalities"]),
                                       title=f"{title}: timing in u", seed=seed),
                  os.path.join(fdir, "timing"))
    plotting.save(plotting.plot_evaluation(row["stability_mean_ari"], stab_cl, pal,
                                           title=f"{title}: evaluation"),
                  os.path.join(fdir, "evaluation"))
    if mds:
        plotting.save(plotting.plot_gene_embedding(D, labels, pal, c["medoids"], s["genes"], seed=seed,
                                                   title=f"{title}: MDS of the {dname} distance"),
                      os.path.join(fdir, "gene_embedding"))


if __name__ == "__main__":
    d = EvalConfig()
    p = argparse.ArgumentParser(description="S7-S8 descriptors and evaluation of a cluster run")
    runs.add_common_args(p, "cluster_run")
    p.add_argument("--n-boot", type=int, default=d.n_boot, help="gene subsamples for stability")
    p.add_argument("--frac", type=float, default=d.frac, help="fraction of genes per subsample")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--axis-alpha", type=float, default=d.axis_alpha,
                   help="an axis is dynamic when its per-axis BH q is below this")
    p.add_argument("--order-tol", type=float, default=d.order_tol,
                   help="axes with u_half closer than this are tied")
    p.add_argument("--min-agreement", type=float, default=d.min_agreement,
                   help="share of genes for a feature to enter the cluster name")
    p.add_argument("--return-threshold", type=float, default=d.return_threshold,
                   help="return at or above this calls a gene transient")
    p.add_argument("--n-lag-boot", type=int, default=d.n_lag_boot,
                   help="bootstrap samples of the median paired lag")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--mds", action="store_true", help="also draw the MDS embedding (slow)")
    p.add_argument("--n-jobs", type=int, default=1, help="accepted, not used by this stage")
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage,
            figures=not a.no_figures, mds=a.mds, n_boot=a.n_boot, frac=a.frac, seed=a.seed,
            axis_alpha=a.axis_alpha, order_tol=a.order_tol, min_agreement=a.min_agreement,
            return_threshold=a.return_threshold, n_lag_boot=a.n_lag_boot)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
