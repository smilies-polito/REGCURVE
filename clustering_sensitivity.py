"""
Sensitivity of a primary cluster run to the clustering technique, on the same distance matrices.

Complete linkage, k-medoids and (for l2) average and Ward linkage are run at the k of the primary
partition, leaving out the primary technique itself.
Leiden keeps its own resolution sweep and silhouette rule, so its number of clusters can differ.
Each partition is compared with the primary one through the ARI and never replaces it.

Outputs: <output>/<dataset>/clustering_sensitivity/<...>/<cluster run>/primary_k_leiden_sweep/
    <set>_labels.tsv, sensitivity.tsv, config.json

    python clustering_sensitivity.py --dataset share_seq --tool cellrank
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import clustering as cl
import runs
from distances import load_distance
from lineage import write_config
from lineage_fit import write_table

STAGE = "clustering_sensitivity"
RUN = "primary_k_leiden_sweep"
TABLE = "sensitivity.tsv"
TABLE_COLUMNS = ["code", "set", "dataset", "tool", "dim", "distance", "primary_method", "primary_k",
                 "method", "status", "reason", "param_name", "param", "k", "silhouette",
                 "ari_vs_primary", "timestamp"]


def fixed_k_methods(distance: str, primary_method: str) -> list:
    methods = ["complete", "kmedoids"] + (["average", "ward"] if distance == "l2" else [])
    return [m for m in methods if m != primary_method]


def compare_methods(D, genes, primary_labels, primary_method: str, distance: str, euclidean: bool,
                    min_cluster_size: int = 10, seed: int = 0) -> tuple[list, dict]:
    """One row per alternative technique and its labels, against the primary partition."""
    k = len(np.unique(primary_labels))
    rows, labels = [], {}
    for method in fixed_k_methods(distance, primary_method) + ["leiden"]:
        cfg = cl.ClusteringConfig(method=method, min_cluster_size=min_cluster_size, seed=seed)
        row = dict(method=method, primary_method=primary_method, primary_k=k)
        try:
            res = cl.PortraitClustering(cfg, euclidean, verbose=False).fit(
                D, genes, param=None if method == "leiden" else k)
        except ValueError as e:
            rows.append(dict(row, status="failed", reason=str(e)))
            continue
        chosen = res.scores.loc[res.scores[res.param_name] == res.param, "silhouette"].iloc[0]
        rows.append(dict(row, status="done", reason="; ".join(res.notes), param_name=res.param_name,
                         param=float(res.param), k=res.k, silhouette=float(chosen),
                         ari_vs_primary=float(adjusted_rand_score(primary_labels, res.labels))))
        labels[method] = res.labels
    return rows, labels


def run(dataset: str, tool: str, output: str, given: dict, lineages=None) -> dict:
    chain = runs.resolve_chain(output, dataset, "cluster_run", given)
    dist_dir = runs.stage_dir(output, dataset, "distances", chain[:5])
    clu_dir = runs.stage_dir(output, dataset, "clusters", chain)
    dcfg, ccfg = runs.read_config(dist_dir), runs.read_config(clu_dir)
    settings = cl.config_from_settings(ccfg["config"])
    distance, euclidean = dcfg["config"]["distance"], bool(dcfg["distance"]["is_euclidean"])
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [RUN])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = runs.set_files(clu_dir, dataset, tool, codes)
    if not files:
        raise FileNotFoundError(f"no cluster file in {clu_dir} for {dataset}/{tool}")
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=RUN, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)),
                 config=dict(fixed_k=fixed_k_methods(distance, settings.method),
                             leiden="13 log-spaced resolutions in [0.1, 10], silhouette rule",
                             min_cluster_size=settings.min_cluster_size, seed=settings.seed))
    timestamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for f in files:
        sid = os.path.basename(f)[:-len(".h5ad")]
        code, dim = runs.split_set(sid)
        c = cl.load_clusters(f)
        D, genes = load_distance(os.path.join(dist_dir, f"{sid}.npz"))
        if not genes.equals(c["genes"]):
            raise ValueError(f"{sid}: genes differ between distances and clusters")
        found, labels = compare_methods(D, genes, c["labels"], settings.method, distance, euclidean,
                                        settings.min_cluster_size, settings.seed)
        rows += [dict(r, code=code, set=sid, dataset=dataset, tool=tool, dim=dim, distance=distance,
                      timestamp=timestamp) for r in found]
        table = pd.DataFrame({"primary": c["labels"], **labels}, index=genes)
        table.to_csv(os.path.join(out_dir, f"{sid}_labels.tsv"), sep="\t", index_label="gene")
        print(f"{sid}: " + ", ".join(f"{r['method']} ARI {r['ari_vs_primary']:.2f}"
                                     for r in found if r["status"] == "done"))
    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(rows), dataset, tool, TABLE_COLUMNS,
                codes=None if codes is None else list(codes))
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Clustering techniques compared with a primary run")
    runs.add_common_args(p, "cluster_run")
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
