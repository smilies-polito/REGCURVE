"""
Cluster annotation: the cluster summaries of evaluation.py with their enriched GO terms.

Assignments are not changed. Each cluster keeps its name and timing summaries and gains the number of
significant term groups and the representatives of its strongest groups.

Outputs: <output>/<dataset>/cluster_annotation/<...>/<cluster run>/<evaluation run>/<enrichment run>/
    <set>_annotation.tsv, annotation.tsv, config.json

    python cluster_annotation.py --dataset share_seq --tool cellrank
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

import runs
from lineage import write_config

STAGE = "cluster_annotation"
TABLE = "annotation.tsv"


def annotate_set(clusters: pd.DataFrame, terms: pd.DataFrame, alpha: float = 0.05,
                 top: int = 5) -> pd.DataFrame:
    """Add the significant terms, term groups and strongest group representatives per cluster."""
    out = clusters.copy()
    out["n_significant_terms"], out["n_term_groups"], out["top_terms"] = 0, 0, ""
    if terms.empty:
        return out
    terms = terms.assign(cluster=terms["cluster"].astype(int))
    terms["group_representative"] = terms["group_representative"].astype(str).str.lower() == "true"
    significant = terms[terms["q"] < alpha]
    for i, c in out["cluster"].items():
        sub = significant[significant["cluster"] == int(c)]
        groups = sub[sub["group_representative"]].sort_values(["q", "p"])
        out.at[i, "n_significant_terms"] = len(sub)
        out.at[i, "n_term_groups"] = len(groups)
        out.at[i, "top_terms"] = "; ".join(
            f"{r['name']} (q={r['q']:.2g}, fold={r['fold']:.2f}, n={int(r['study_count'])})"
            for _, r in groups.head(top).iterrows())
    return out


def run(dataset: str, tool: str, output: str, given: dict, lineages=None,
        enrichment_run: str | None = None, top: int = 5) -> dict:
    chain = runs.resolve_chain(output, dataset, "eval_run", given)
    eval_dir = runs.stage_dir(output, dataset, "evaluation", chain)
    enrich_root = runs.stage_dir(output, dataset, "enrichment", chain[:6])
    enrichment_run = runs._resolve(output, dataset, "enrichment", chain[:6], enrichment_run,
                                   "enrichment_run")
    enrich_dir = os.path.join(enrich_root, enrichment_run)
    alpha = float(runs.read_config(enrich_dir)["config"]["alpha"])
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [enrichment_run])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = runs.set_files(eval_dir, dataset, tool, codes, suffix="_clusters.tsv")
    if not files:
        raise FileNotFoundError(f"no evaluated cluster table in {eval_dir} for {dataset}/{tool}")
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=enrichment_run, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=dict(alpha=alpha, top_terms=top))
    tables = []
    for f in files:
        sid = os.path.basename(f)[:-len("_clusters.tsv")]
        path = os.path.join(enrich_dir, f"{sid}_clusters.tsv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing")
        table = annotate_set(pd.read_csv(f, sep="\t"), pd.read_csv(path, sep="\t"), alpha, top)
        table.insert(0, "set", sid)
        table.to_csv(os.path.join(out_dir, f"{sid}_annotation.tsv"), sep="\t", index=False)
        tables.append(table)
        print(f"{sid}: {len(table)} clusters annotated")
    existing = sorted(runs.set_files(out_dir, dataset, tool, None, suffix="_annotation.tsv"))
    pd.concat([pd.read_csv(f, sep="\t") for f in existing], ignore_index=True).to_csv(
        os.path.join(out_dir, TABLE), sep="\t", index=False)
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, tables=tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Annotate the clusters of an evaluated run")
    runs.add_common_args(p, "eval_run")
    p.add_argument("--enrichment-run", default=None)
    p.add_argument("--top-terms", type=int, default=5)
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, a.enrichment_run, a.top_terms)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
