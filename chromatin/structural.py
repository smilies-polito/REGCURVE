"""
Contribution of chromatin: how does adding the chromatin curves (P, D) to the expression curve (E)
change the clustering of a lineage's genes, and does the change come from each gene's own chromatin?

Genes: the 3d set of one lineage (screened, enhancer-linked) restricted to genes whose E axis is in
the portrait (E received a p-value in gene selection), so that E alone can be clustered. Genes whose
E axis is zero are excluded and counted (n_excluded_E0).

Representations, rebuilt from the portraits' centred, noise-scaled curves z, concatenated per gene
and brought to unit size like the portraits; genes compared with L2:
    E (reference), E+P, E+D, E+P+D

k per representation: each representation is clustered with the rule of the primary cluster run
(read from its config.json: k-medoids over k_min..k_max, smallest cluster >= min_cluster_size, best
silhouette; same n_init and seed), so each representation has its own k.

Observed statistics, each joint partition against the E partition of the same genes:
    homogeneity    each joint cluster holds genes of one E cluster (labels_true = E)
    completeness   each E cluster stays in one joint cluster
    silhouette     on the representation's own distance, at its chosen k
    stability      mean / SD ARI between the partition and partitions of n_boot random gene
                   subsets (frac of the genes) at the same k
    ari_vs_E       secondary, for comparison with earlier runs
    contingency    genes per (E cluster, joint cluster)

Own vs swapped chromatin null, per joint representation, n_perm times: every gene keeps its E and
receives the chromatin curves of one other gene (one permutation shared by P and D); same scaling
and distance; k-medoids at the OBSERVED k of the representation (no sweep); compared with the same
E partition. For homogeneity, completeness and silhouette:
    p_<stat>     (1 + #{|null - mean(null)| >= |obs - mean(null)|}) / (1 + n_perm), two-sided
    dir_<stat>   above | below: sign of obs - mean(null)
BH across all tests of a run is applied by chromatin/structural_bh.py once every dataset/tool is done.

Outputs: <output>/<dataset>/chromatin_structure/<...>/<cluster run>/<run>/
    structure_<tool>.tsv, contingency_<tool>.tsv, null_<tool>.tsv, <set>_labels.tsv, config.json
One file per tool, so that the CellRank and Palantir jobs never write the same file.

    python -m chromatin.structural --dataset share_seq --tool cellrank --distance-run l2 \\
        --cluster-run kmedoids_k2-15_init5_min10_seed0
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure, silhouette_score

import clustering as cl
import runs
from distances import make_distance
from lineage import fmt, write_config
from portraits import load_set, scale_to_unit

STAGE = "chromatin_structure"
JOINT = (("E", "P"), ("E", "D"), ("E", "P", "D"))
TESTED = ("homogeneity", "completeness", "silhouette")
TABLE_COLUMNS = (["code", "set", "dataset", "tool", "representation", "n_genes", "n_excluded_E0", "n_used_P",
                  "n_used_D", "k", "k_E", "silhouette", "stability", "stability_sd", "homogeneity",
                  "completeness", "ari_vs_E"]
                 + [f"{x}_{s}" for s in TESTED for x in ("null_mean", "null_sd", "null_q025", "null_q975", "p", "dir")]
                 + ["n_perm", "notes", "timestamp"])


@dataclass
class StructureConfig:
    n_perm: int = 1000         # smallest two-sided p = 1 / (1 + n_perm)
    n_boot: int = 20
    frac: float = 0.8
    seed: int = 0

    def __post_init__(self):
        if not 0 < float(self.frac) < 1:
            raise ValueError("need 0 < frac < 1")
        if min(int(self.n_perm), int(self.n_boot)) < 1:
            raise ValueError("n_perm and n_boot must be positive")


def run_name(c: StructureConfig) -> str:
    return f"eused_kselect_perm{int(c.n_perm)}_boot{int(c.n_boot)}x{fmt(float(c.frac))}_seed{int(c.seed)}"


def clustering_config(clu_dir: str) -> cl.ClusteringConfig:
    """The selection rule of the primary cluster run, from its config.json."""
    c = runs.read_config(clu_dir)["config"]
    if c.get("method") != "kmedoids":
        raise ValueError(f"the primary cluster run must use kmedoids, got {c.get('method')!r}")
    return cl.ClusteringConfig(method="kmedoids", k_min=int(c["k_min"]), k_max=int(c["k_max"]),
                               kmedoids_n_init=int(c["n_init"]), min_cluster_size=int(c["min_cluster_size"]),
                               seed=int(c["seed"]))


# ============================================================== representations
def curve_representation(Z, modalities, axes, scale: str) -> np.ndarray:
    """Unit-size portraits on `axes` (G, P, len(axes))."""
    return scale_to_unit(Z[:, :, [list(modalities).index(m) for m in axes]], scale)[0]


def permute_chromatin(Z, modalities, axes, rng) -> np.ndarray:
    """Z with the non-E axes of `axes` moved to other genes (one permutation for all of them)."""
    out = Z.copy()
    idx = [list(modalities).index(m) for m in axes if m != "E"]
    perm = rng.permutation(Z.shape[0])
    out[:, :, idx] = Z[perm][:, :, idx]
    return out


def l2(X) -> np.ndarray:
    return make_distance("l2").matrix(X)


# ================================================================== statistics
def silhouette(D, labels) -> float:
    n = len(np.unique(labels))
    return float(silhouette_score(D, labels, metric="precomputed")) if 1 < n < len(labels) else np.nan


def compare(base_labels, labels) -> tuple[float, float]:
    """(homogeneity, completeness) of `labels` with respect to the E partition `base_labels`."""
    h, c, _ = homogeneity_completeness_v_measure(base_labels, labels)
    return float(h), float(c)


def stability(D, labels, k: int, method, n_boot: int, frac: float, seed: int) -> tuple[float, float]:
    """Mean and SD of ARI between the full partition and partitions of random gene subsets (same k)."""
    rng = np.random.default_rng(seed)
    G = D.shape[0]
    size = min(G, max(k + 1, int(round(frac * G))))
    out = []
    for b in range(int(n_boot)):
        idx = np.sort(rng.choice(G, size=size, replace=False))
        out.append(adjusted_rand_score(labels[idx], method.labels(D[np.ix_(idx, idx)], k, seed=seed + b + 1)))
    return float(np.mean(out)), float(np.std(out))


def two_sided(obs: float, null: np.ndarray) -> tuple[float, str, dict]:
    """Two-sided permutation p, direction and null summary (non-finite null values left out)."""
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or null.size == 0:
        return np.nan, "", dict(null_mean=np.nan, null_sd=np.nan, null_q025=np.nan, null_q975=np.nan)
    m = float(null.mean())
    p = (1 + int((np.abs(null - m) >= abs(obs - m)).sum())) / (1 + null.size)
    summary = dict(null_mean=m, null_sd=float(null.std()), null_q025=float(np.quantile(null, 0.025)),
                   null_q975=float(np.quantile(null, 0.975)))
    return float(p), "above" if obs > m else "below", summary


def null_iteration(Z, mods, axes, scale, base_labels, k, method, seed: int, i: int) -> dict:
    rng = np.random.default_rng(seed + 1000 + i)
    D = l2(curve_representation(permute_chromatin(Z, mods, axes, rng), mods, axes, scale))
    lab = method.labels(D, k, seed=seed)
    h, c = compare(base_labels, lab)
    return dict(iteration=i, homogeneity=h, completeness=c, silhouette=silhouette(D, lab))


# ==================================================================== analysis
def analyse_set(Z, modalities, scale, ccfg: cl.ClusteringConfig, cfg: StructureConfig, n_jobs: int = 1):
    """Rows of the statistics table, contingency rows, null rows and labels of one set.
    Z: (G, P, M) centred noise-scaled curves of the analysed genes (E in the portrait)."""
    mods = list(modalities)
    used = np.abs(Z).sum(axis=1) > 0                                    # (G, M) axis in the portrait
    if not used[:, mods.index("E")].all():
        raise ValueError("every analysed gene must have its E axis in the portrait")
    G = Z.shape[0]
    common = dict(n_genes=G, n_used_P=int(used[:, mods.index("P")].sum()),
                  n_used_D=int(used[:, mods.index("D")].sum()))
    pc = cl.PortraitClustering(ccfg, verbose=False)
    method = pc.method
    rows, cont, nulls, labels = [], [], [], {}

    def observed(axes):
        D = l2(curve_representation(Z, mods, axes, scale))
        res = pc.fit(D, np.arange(G).astype(str))
        st, sd = stability(D, res.labels, res.k, method, cfg.n_boot, cfg.frac, cfg.seed)
        return D, res, dict(k=res.k, silhouette=silhouette(D, res.labels), stability=st, stability_sd=sd,
                            notes="; ".join(res.notes))

    _, base, row = observed(("E",))
    k_E = base.k
    labels["E"] = base.labels
    rows.append(dict(common, representation="E", k_E=k_E, homogeneity=1.0, completeness=1.0, ari_vs_E=1.0, **row))
    for axes in JOINT:
        name = "+".join(axes)
        D, res, row = observed(axes)
        labels[name] = res.labels
        h, c = compare(base.labels, res.labels)
        obs = dict(homogeneity=h, completeness=c, silhouette=row["silhouette"])
        tab = pd.crosstab(base.labels, res.labels)
        cont += [dict(representation=name, cluster_E=int(i), cluster=int(j), n_genes=int(tab.at[i, j]))
                 for i in tab.index for j in tab.columns if tab.at[i, j] > 0]
        null = pd.DataFrame(Parallel(n_jobs=n_jobs)(
            delayed(null_iteration)(Z, mods, axes, scale, base.labels, res.k, method, cfg.seed, i)
            for i in range(int(cfg.n_perm))))
        null.insert(0, "representation", name)
        nulls.append(null)
        tests = {}
        for s in TESTED:
            p, d, summ = two_sided(obs[s], null[s].to_numpy(dtype=np.float64))
            tests.update({f"{x}_{s}": v for x, v in summ.items()})
            tests.update({f"p_{s}": p, f"dir_{s}": d})
        rows.append(dict(common, representation=name, k_E=k_E, homogeneity=h, completeness=c,
                         ari_vs_E=float(adjusted_rand_score(base.labels, res.labels)),
                         n_perm=int(cfg.n_perm), **row, **tests))
    return rows, cont, pd.concat(nulls, ignore_index=True), pd.DataFrame(labels)


# ========================================================================== run
def run(dataset: str, tool: str, output: str, given: dict, lineages=None, n_jobs: int = 1, **cfg) -> dict:
    config = StructureConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "cluster_run", given)
    por_dir = runs.stage_dir(output, dataset, "portraits", chain[:4])
    dist_dir = runs.stage_dir(output, dataset, "distances", chain[:5])
    clu_dir = runs.stage_dir(output, dataset, "clusters", chain)
    if runs.read_config(dist_dir)["config"]["distance"] != "l2":
        raise ValueError("the structural test needs an l2 distance run (curves are compared with l2)")
    ccfg = clustering_config(clu_dir)
    scale = runs.read_config(por_dir)["normalization"]["scale"]
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = [f for f in runs.set_files(clu_dir, dataset, tool, codes)
             if runs.split_set(os.path.basename(f)[:-len(".h5ad")])[1] == "3d"]
    if not files:
        raise FileNotFoundError(f"no 3d cluster file in {clu_dir} for {dataset}/{tool}")
    os.makedirs(out_dir, exist_ok=True)
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=asdict(config), clustering=asdict(ccfg))
    timestamp = datetime.now().isoformat(timespec="seconds")
    rows, cont, nulls = [], [], []
    for f in files:
        sid = os.path.basename(f)[:-len(".h5ad")]
        code, _ = runs.split_set(sid)
        s = load_set(os.path.join(por_dir, f"{sid}.h5ad"))
        use_E = s["obs"]["used_E"].to_numpy(dtype=bool)                  # E in the portrait
        found, ct, nl, lab = analyse_set(s["Z"][use_E], s["modalities"], scale, ccfg, config, n_jobs)
        ident = dict(code=code, set=sid, dataset=dataset, tool=tool)
        rows += [dict(ident, n_excluded_E0=int((~use_E).sum()), timestamp=timestamp, **r) for r in found]
        cont += [dict(ident, **r) for r in ct]
        nulls.append(nl.assign(**ident))
        lab.index = s["genes"][use_E]
        lab.to_csv(os.path.join(out_dir, f"{sid}_labels.tsv"), sep="\t", index_label="gene")
        for r in found:
            line = f"{sid} {r['representation']}: k {r['k']} (E {r['k_E']}), stability {r['stability']:.2f}"
            if r["representation"] != "E":
                line += "; " + ", ".join(f"{s_} {r[s_]:.3f} (null {r[f'null_mean_{s_}']:.3f}, p {r[f'p_{s_}']:.4f}, "
                                         f"{r[f'dir_{s_}']})" for s_ in TESTED)
            print(line, flush=True)
    pd.DataFrame(rows).reindex(columns=TABLE_COLUMNS).to_csv(
        os.path.join(out_dir, f"structure_{tool}.tsv"), sep="\t", index=False, na_rep="")
    pd.DataFrame(cont).to_csv(os.path.join(out_dir, f"contingency_{tool}.tsv"), sep="\t", index=False)
    pd.concat(nulls, ignore_index=True).to_csv(os.path.join(out_dir, f"null_{tool}.tsv"), sep="\t", index=False)
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, rows=rows)


if __name__ == "__main__":
    d = StructureConfig()
    p = argparse.ArgumentParser(description="Contribution of chromatin to the clustering of a lineage")
    runs.add_common_args(p, "cluster_run")
    p.add_argument("--n-perm", type=int, default=d.n_perm, help="own vs swapped chromatin permutations")
    p.add_argument("--n-boot", type=int, default=d.n_boot, help="gene subsamples for stability")
    p.add_argument("--frac", type=float, default=d.frac)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, n_jobs=a.n_jobs,
            n_perm=a.n_perm, n_boot=a.n_boot, frac=a.frac, seed=a.seed)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
