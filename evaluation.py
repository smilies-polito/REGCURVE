"""
S7 + S8 -- descriptors and evaluation of one cluster run.

Per set (one lineage, one dimension):
    descriptors   timing in u of each used axis of each gene (u at the extreme, u at half change,
                  width 10-90%, direction) and the order of half-change events (TimingDescriptors);
                  energy share of each axis in the portrait (from portraits.py)
    clusters      per cluster: size, medoid, median energy share per axis, share of members with
                  per-axis p < 0.05 (descriptive), median strength, median u_half per axis,
                  most frequent event order
    chromatin     E-only portraits, same normalization, same distance, same technique and
                  parameter: ARI with the 3D/2D clusters and the genes that change cluster
                  (ChromatinValue). If they barely change, P and D add nothing.
    stability     re-clustering of gene subsamples on the stored distance (Stability)
    decomposition (warping distances only) do "shape clusters x tertiles of u_half_E" reproduce
                  the clusters of the l2 distance on the same portraits? (DecompositionCheck)
    figures       choice of k, distance heatmap, clusters in 3D (3d sets), timing, agreement

Not here: invariance to monotone transforms of pseudotime holds by construction (u is the
weighted ECDF of tau, lineage.py); stability over cell resamples needs refitting.

Outputs: <output>/<dataset>/evaluation/<...>/<cluster run>/<evaluation run>/
    <set>_genes.tsv, <set>_clusters.tsv, <set>_chromatin_changed.tsv, figures/<set>/*,
    evaluation.tsv, config.json

    python evaluation.py --dataset share_seq --tool palantir
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

import runs
import utils
from lineage import fmt, write_config
from lineage_fit import write_table

STAGE = "evaluation"
TABLE = "evaluation.tsv"
TABLE_COLUMNS = ["code", "set", "dataset", "tool", "dim", "n_genes", "k", "silhouette",
                 "stability_mean_ari", "stability_sd_ari", "ari_E_only_vs_full", "frac_changed",
                 "ari_shape_vs_l2", "ari_shape_x_timing_vs_l2", "median_energy_E",
                 "median_energy_P", "median_energy_D", "timestamp"]


# ================================================================ descriptors (S7)
@dataclass
class TimingDescriptors:
    """Between-gene timing in u (TI-clock invariant). NaN for axes that are not used."""
    u_peak: dict
    u_half: dict
    width: dict
    direction: dict
    order: str

    @classmethod
    def from_curve(cls, u, curve, modalities, dynamic=None) -> "TimingDescriptors":
        u = np.asarray(u, dtype=np.float64)
        curve = np.asarray(curve, dtype=np.float64)
        dynamic = (True,) * len(modalities) if dynamic is None else tuple(bool(d) for d in dynamic)
        peak, half, width, direction = {}, {}, {}, {}
        for j, m in enumerate(modalities):
            f = curve[:, j]
            if not dynamic[j] or not np.all(np.isfinite(f)):
                peak[m] = half[m] = width[m] = direction[m] = np.nan
                continue
            d = f - f[0]
            i_star = int(np.argmax(np.abs(d)))
            delta = d[i_star]
            if delta == 0:
                peak[m] = half[m] = width[m] = direction[m] = np.nan
                continue
            y = d[: i_star + 1] / delta                      # 0 at start, 1 at the extreme
            uu = u[: i_star + 1]
            peak[m] = float(u[i_star])
            half[m] = utils.first_crossing(uu, y, 0.5)
            width[m] = utils.first_crossing(uu, y, 0.9) - utils.first_crossing(uu, y, 0.1)
            direction[m] = float(np.sign(delta))
        timed = sorted((half[m], m) for m in modalities if np.isfinite(half[m]))
        return cls(peak, half, width, direction, "<".join(m for _, m in timed))

    def to_dict(self) -> dict:
        out = {}
        for name in ("u_peak", "u_half", "width", "direction"):
            for m, v in getattr(self, name).items():
                out[f"{name}_{m}"] = v
        out["order"] = self.order
        return out


def timing_table(s: dict) -> pd.DataFrame:
    mods = s["modalities"]
    used = np.column_stack([s["obs"][f"used_{m}"].to_numpy(dtype=bool) for m in mods])
    return pd.DataFrame([TimingDescriptors.from_curve(s["u"], s["F"][i], mods, used[i]).to_dict()
                         for i in range(len(s["genes"]))], index=s["genes"])


# ================================================================== checks (S8)
class DecompositionCheck:
    def run(self, labels_shape, labels_l2, u_half_E, lineage: str) -> tuple[pd.DataFrame, np.ndarray]:
        u_half_E = pd.Series(np.asarray(u_half_E, dtype=np.float64))
        tert = pd.qcut(u_half_E.rank(method="first"), 3, labels=["early", "mid", "late"]).astype(str)
        tert[u_half_E.isna().to_numpy()] = "na"
        combined = np.array([f"{a}_{b}" for a, b in zip(labels_shape, tert)])
        row = dict(lineage=lineage,
                   ari_combined_vs_l2=adjusted_rand_score(labels_l2, combined),
                   ari_shape_vs_l2=adjusted_rand_score(labels_l2, labels_shape),
                   ari_tertiles_vs_l2=adjusted_rand_score(labels_l2, tert),
                   k_l2=len(np.unique(labels_l2)), k_shape=len(np.unique(labels_shape)),
                   n_combined=len(np.unique(combined)))
        return pd.DataFrame([row]), tert.to_numpy()


class ChromatinValue:
    def run(self, genes, labels_full, labels_E, lineage: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """ARI(E-only, full) and the genes whose cluster changes after Hungarian matching."""
        genes = pd.Index(genes)
        a, b = np.asarray(labels_E), np.asarray(labels_full)
        ca, cb = np.unique(a), np.unique(b)
        C = np.array([[np.sum((a == i) & (b == j)) for j in cb] for i in ca])
        ri, ci = linear_sum_assignment(-C)
        mapping = {ca[i]: cb[j] for i, j in zip(ri, ci)}
        mapped = np.array([mapping.get(x, -1) for x in a])
        changed = mapped != b
        genes_tab = pd.DataFrame(dict(lineage=lineage, gene=genes, cluster_full=b, cluster_E_only=a,
                                      E_only_matched_to=mapped, changed=changed))
        summary = pd.DataFrame([dict(lineage=lineage, ari_E_only_vs_full=adjusted_rand_score(b, a),
                                     k_full=len(cb), k_E_only=len(ca), n_genes=len(genes),
                                     n_changed=int(changed.sum()), frac_changed=float(changed.mean()))])
        return summary, genes_tab[genes_tab.changed].drop(columns="changed")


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


def cluster_summary(s: dict, labels, medoids, timing: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    obs, mods = s["obs"], s["modalities"]
    rows = []
    for c in sorted(np.unique(labels)):
        sel = labels == c
        r = dict(cluster=int(c), size=int(sel.sum()), medoid=medoids[int(c)],
                 median_strength=float(np.nanmedian(obs["strength"].to_numpy()[sel])))
        for m in mods:
            r[f"median_energy_{m}"] = float(np.nanmedian(obs[f"energy_{m}"].to_numpy()[sel]))
            p = obs[f"p_{m}"].to_numpy(dtype=float)[sel] if f"p_{m}" in obs else np.full(sel.sum(), np.nan)
            r[f"frac_p_below_{fmt(alpha)}_{m}"] = float(np.mean(p < alpha))
            r[f"median_u_half_{m}"] = float(np.nanmedian(timing[f"u_half_{m}"].to_numpy()[sel])) \
                if np.isfinite(timing[f"u_half_{m}"].to_numpy()[sel]).any() else np.nan
        orders = timing["order"].to_numpy()[sel]
        vals, counts = np.unique(orders, return_counts=True)
        r["top_order"] = vals[np.argmax(counts)] if len(vals) else ""
        r["top_order_frac"] = float(counts.max() / sel.sum()) if len(vals) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ====================================================================== run
@dataclass
class EvalConfig:
    n_boot: int = 50
    frac: float = 0.8
    seed: int = 0

    def __post_init__(self):
        if int(self.n_boot) < 1 or not 0 < float(self.frac) < 1:
            raise ValueError("need n_boot >= 1 and 0 < frac < 1")


def run_name(c: EvalConfig) -> str:
    return f"boot{int(c.n_boot)}_frac{fmt(float(c.frac))}_seed{int(c.seed)}"


def run(dataset: str, tool: str, output: str, given: dict, lineages=None, n_jobs: int = 1,
        chromatin: bool = True, decomposition: bool = True, figures: bool = True,
        mds: bool = False, **cfg) -> dict:
    import clustering as cl
    from distances import L2Distance, load_distance, make_distance
    from portraits import load_set, scale_to_unit

    config = EvalConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "cluster_run", given)
    por_dir = runs.stage_dir(output, dataset, "portraits", chain[:4])
    dist_dir = runs.stage_dir(output, dataset, "distances", chain[:5])
    clu_dir = runs.stage_dir(output, dataset, "clusters", chain)
    pcfg, dcfg, ccfg = (runs.read_config(d) for d in (por_dir, dist_dir, clu_dir))
    dist_settings = dict(dcfg["config"])
    dname = dist_settings.pop("distance")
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
    scale = pcfg["normalization"]["scale"]
    rows = []
    for f in files:
        sid = os.path.basename(f)[:-len(".h5ad")]
        code, dim = runs.split_set(sid)
        s = load_set(os.path.join(por_dir, f"{sid}.h5ad"))
        D, dgenes = load_distance(os.path.join(dist_dir, f"{sid}.npz"))
        c = cl.load_clusters(f)
        if not (s["genes"].equals(dgenes) and dgenes.equals(c["genes"])):
            raise ValueError(f"{sid}: genes differ between portraits, distances and clusters")
        labels, mods, lin = c["labels"], s["modalities"], f"{code} {dim}"
        sil = float(c["scores"].loc[c["scores"][c["param_name"]] == c["param"], "silhouette"].iloc[0])
        row = dict(code=code, set=sid, dataset=dataset, tool=tool, dim=dim, n_genes=len(labels),
                   k=c["k"], silhouette=sil, timestamp=timestamp)
        for m in mods:
            row[f"median_energy_{m}"] = float(np.nanmedian(s["obs"][f"energy_{m}"]))

        timing = timing_table(s)
        genes_tab = s["obs"].join(timing)
        genes_tab.insert(0, "cluster", labels)
        clus_tab = cluster_summary(s, labels, c["medoids"], timing)
        stab, stab_cl = Stability(config.n_boot, config.frac, config.seed).run(
            D, labels, method, c["param"], lin)
        row.update(stability_mean_ari=float(stab.mean_ari.iloc[0]),
                   stability_sd_ari=float(stab.sd_ari.iloc[0]))
        clus_tab = clus_tab.merge(stab_cl[["cluster", "mean_jaccard"]], on="cluster", how="left")
        quiet = cl.PortraitClustering(clu_config, euclidean, verbose=False)
        dist = make_distance(dname, n_jobs=n_jobs, verbose=False, **dist_settings)

        changed = pd.DataFrame()
        if chromatin and len(mods) > 1:
            XE, size = scale_to_unit(s["Z"][:, :, :1], scale)
            keep = size > 0
            if keep.sum() >= 3:
                DE = dist.matrix(XE[keep], n_jobs=n_jobs)
                labE = quiet.fit(DE, s["genes"][keep], param=c["param"]).labels
                chrom, changed = ChromatinValue().run(s["genes"][keep], labels[keep], labE, lin)
                row.update(ari_E_only_vs_full=float(chrom.ari_E_only_vs_full.iloc[0]),
                           frac_changed=float(chrom.frac_changed.iloc[0]))
                genes_tab["cluster_E_only"] = pd.Series(labE, index=s["genes"][keep])
        if decomposition and dname != "l2":
            D_l2 = L2Distance().matrix(s["X"])
            l2_cfg = cl.ClusteringConfig(**{**asdict(clu_config), "method": "ward"
                                            if clu_config.method in ("average", "complete") else
                                            clu_config.method})
            lab_l2 = cl.PortraitClustering(l2_cfg, True, verbose=False).fit(D_l2, s["genes"]).labels
            dec, tert = DecompositionCheck().run(labels, lab_l2, timing["u_half_E"], lin)
            row.update(ari_shape_vs_l2=float(dec.ari_shape_vs_l2.iloc[0]),
                       ari_shape_x_timing_vs_l2=float(dec.ari_combined_vs_l2.iloc[0]))
            genes_tab["cluster_l2"] = lab_l2
            genes_tab["u_half_E_tertile"] = tert

        os.makedirs(out_dir, exist_ok=True)
        genes_tab.to_csv(os.path.join(out_dir, f"{sid}_genes.tsv"), sep="\t", index_label="gene")
        clus_tab.to_csv(os.path.join(out_dir, f"{sid}_clusters.tsv"), sep="\t", index=False)
        if len(changed):
            changed.to_csv(os.path.join(out_dir, f"{sid}_chromatin_changed.tsv"), sep="\t", index=False)
        if figures:
            _figures(os.path.join(out_dir, "figures", sid), s, D, c, timing, row, stab_cl, dname, mds,
                     config.seed)
        rows.append(row)
        extra = (f", E-only ARI {row['ari_E_only_vs_full']:.2f}" if "ari_E_only_vs_full" in row else "")
        print(f"{sid}: k {c['k']}, stability ARI {row['stability_mean_ari']:.2f}{extra}; median "
              f"energy " + ", ".join(f"{m} {row[f'median_energy_{m}']:.2f}" for m in mods))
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
    aris = {k: row[k] for k in ("stability_mean_ari", "ari_E_only_vs_full", "ari_shape_vs_l2",
                                "ari_shape_x_timing_vs_l2") if k in row}
    plotting.save(plotting.plot_evaluation(aris, stab_cl, pal, title=f"{title}: evaluation"),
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
    p.add_argument("--no-chromatin", action="store_true", help="skip the E-only comparison")
    p.add_argument("--no-decomposition", action="store_true", help="skip the l2 comparison")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--mds", action="store_true", help="also draw the MDS embedding (slow)")
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, n_jobs=a.n_jobs,
            chromatin=not a.no_chromatin, decomposition=not a.no_decomposition,
            figures=not a.no_figures, mds=a.mds, n_boot=a.n_boot, frac=a.frac, seed=a.seed)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
