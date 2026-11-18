"""
Contribution of chromatin: do portrait distances recover GO annotations better when P and D are added?

Genes: selected genes of a set whose E axis is dynamic (per-axis BH q below axis_alpha) and that are
annotated in GO Biological Process. Representations are rebuilt from the centred, noise-scaled curves
and brought to unit size: E, E+P, E+D and E+P+D for 3d sets; E and E+P for 2d sets.

A GO term is tested if it annotates min_term_size..max_term_size universe genes and at least
min_term_genes analysed genes. Each gene is scored by the share of its k nearest neighbours with the
term (itself excluded). T = mean AUROC over terms.

    l2       all genes; intervals of paired differences over random 80% gene subsets
    elastic  all representations on a few random subsets of 1000 genes; mean and range

Outputs: <output>/<dataset>/chromatin_value/<...>/<portrait run>/<run>/
    scores.tsv, comparisons.tsv, config.json

    python chromatin_value.py --dataset share_seq --tool cellrank --distance l2
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.stats import rankdata

import runs
from clustering import universe
from distances import make_distance
from enrichment import GO_ROOT, GOResources
from evaluation import dynamic_axes
from gene_labels import axis_qvalues
from lineage import fmt, write_config
from lineage_fit import write_table
from portraits import load_set, scale_to_unit

STAGE = "chromatin_value"
SCORES = "scores.tsv"
COMPARISONS = "comparisons.tsv"
SCORE_COLUMNS = ["code", "set", "dataset", "tool", "dim", "distance", "representation", "knn", "subset",
                 "n_genes", "n_terms", "T", "timestamp"]
COMPARISON_COLUMNS = ["code", "set", "dataset", "tool", "dim", "distance", "knn", "representation",
                      "baseline", "n_genes", "n_terms", "difference_all_genes", "mean_difference",
                      "low", "high", "interval", "n_subsets", "positive", "same_direction_all_knn",
                      "improvement", "timestamp"]
REPRESENTATIONS = {"3d": (("E",), ("E", "P"), ("E", "D"), ("E", "P", "D")),
                   "2d": (("E",), ("E", "P"))}
BASELINES = {"3d": (("E+P", "E"), ("E+D", "E"), ("E+P+D", "E"), ("E+P+D", "E+P"), ("E+P+D", "E+D")),
             "2d": (("E+P", "E"),)}


@dataclass
class ChromatinConfig:
    distance: str = "l2"
    knn: tuple = (10, 30, 100)
    n_subsets: int = 50
    frac: float = 0.8
    elastic_subsets: int = 5
    elastic_genes: int = 1000
    axis_alpha: float = 0.05
    min_term_size: int = 10
    max_term_size: int = 500
    min_term_genes: int = 5
    n_points: int = 50
    symmetrize: bool = True
    seed: int = 0

    def __post_init__(self):
        if self.distance not in ("l2", "elastic"):
            raise ValueError("distance must be l2 or elastic")
        if not self.knn or min(int(k) for k in self.knn) < 1:
            raise ValueError("knn values must be positive")
        if not 0 < float(self.frac) < 1:
            raise ValueError("need 0 < frac < 1")
        if int(self.n_subsets) < 1 or int(self.elastic_subsets) < 1 or int(self.elastic_genes) < 3:
            raise ValueError("need positive subset settings")


def run_name(c: ChromatinConfig) -> str:
    knn = "-".join(str(int(k)) for k in c.knn)
    design = (f"sub{int(c.n_subsets)}x{fmt(float(c.frac))}" if c.distance == "l2"
              else f"sub{int(c.elastic_subsets)}x{int(c.elastic_genes)}")
    return (f"{c.distance}_knn{knn}_{design}_axisq{fmt(float(c.axis_alpha))}"
            f"_terms{c.min_term_size}-{c.max_term_size}_min{c.min_term_genes}_seed{int(c.seed)}")


# ===================================================================== annotations
def term_matrix(res: GOResources, universe_genes, analysed, cfg: ChromatinConfig) -> tuple:
    """(rows, Y, terms): positions of annotated analysed genes, genes x terms, GO ids (BP)."""
    assoc = res.ns2assoc["BP"]
    expanded = {}

    def terms_of(gene_id):
        if gene_id not in expanded:
            found = set()
            for t in assoc[gene_id]:
                found.add(t)
                found |= set(res.dag[t].get_all_parents())
            expanded[gene_id] = found
        return expanded[gene_id]

    mapped, _ = res.map_genes(list(universe_genes))
    population = {i for i in mapped.values() if i in assoc}
    size = Counter(t for i in population for t in terms_of(i))
    allowed = {t for t, n in size.items() if cfg.min_term_size <= n <= cfg.max_term_size}
    gene_ids, _ = res.map_genes(list(analysed))
    rows = [i for i, g in enumerate(analysed) if gene_ids.get(g) in assoc]
    members = [terms_of(gene_ids[analysed[i]]) & allowed for i in rows]
    counts = Counter(t for m in members for t in m)
    terms = sorted(t for t, n in counts.items() if n >= cfg.min_term_genes)
    index = {t: j for j, t in enumerate(terms)}
    i_, j_ = zip(*((i, index[t]) for i, m in enumerate(members) for t in m if t in index)) \
        if counts and terms else ((), ())
    Y = sp.csr_matrix((np.ones(len(i_), dtype=np.float32), (i_, j_)), shape=(len(rows), len(terms)))
    return np.asarray(rows, dtype=int), Y, terms


# ======================================================================== scoring
def build_representations(Z, modalities, representations, scale: str) -> tuple[dict, np.ndarray]:
    """{name: unit-size portraits} on the genes with non-zero size in every representation."""
    Z = np.asarray(Z, dtype=np.float64)
    modalities = list(modalities)
    out, keep = {}, np.ones(Z.shape[0], dtype=bool)
    for axes in representations:
        X, size = scale_to_unit(Z[:, :, [modalities.index(m) for m in axes]], scale)
        out["+".join(axes)] = X
        keep &= size > 0
    return {name: X[keep] for name, X in out.items()}, keep


def neighbour_order(D, n_keep: int) -> np.ndarray:
    """(G, n_keep) nearest other genes of each gene, closest first."""
    D = np.array(D, dtype=np.float32)
    np.fill_diagonal(D, np.inf)
    n_keep = min(int(n_keep), D.shape[0] - 1)
    nearest = np.argpartition(D, n_keep - 1, axis=1)[:, :n_keep]
    values = np.take_along_axis(D, nearest, axis=1)
    return np.take_along_axis(nearest, np.argsort(values, axis=1, kind="stable"), axis=1).astype(np.int32)


def knn_graph(order, idx, k: int) -> sp.csr_matrix:
    """Row-normalized graph on `idx`: each gene's k nearest genes that are also in `idx`."""
    idx = np.asarray(idx, dtype=int)
    position = np.full(order.shape[0], -1, dtype=np.int32)
    position[idx] = np.arange(idx.size)
    local = position[order[idx]]
    present = local >= 0
    chosen = present & (np.cumsum(present, axis=1) <= int(k))
    rows, cols = np.nonzero(chosen)
    n = np.maximum(chosen.sum(axis=1), 1)
    return sp.csr_matrix(((1.0 / n[rows]).astype(np.float32), (rows, local[rows, cols])),
                         shape=(idx.size, idx.size))


def term_auc(A, Y) -> np.ndarray:
    """AUROC per term of the neighbour-voting score; NaN without positives or negatives."""
    scores = np.asarray((A @ Y).todense(), dtype=np.float32)
    truth = Y.toarray().astype(bool)
    n_pos = truth.sum(axis=0).astype(np.float64)
    n_neg = truth.shape[0] - n_pos
    ranks = rankdata(scores, axis=0)
    total = (ranks * truth).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (total - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    auc[(n_pos == 0) | (n_neg == 0)] = np.nan
    return auc


def evaluate(orders: dict, idx, Y, knn) -> dict:
    out = {}
    sub = Y[idx]
    for name, order in orders.items():
        for k in knn:
            out[(name, int(k))] = float(np.nanmean(term_auc(knn_graph(order, idx, k), sub)))
    return out


def l2_matrix(X, n_jobs=1):
    return make_distance("l2").matrix(X)


def score_set(representations: dict, Y, cfg: ChromatinConfig, distance_matrix, n_jobs: int = 1) -> list:
    """Rows of (representation, knn, subset, n_genes, T); subset -1 is all genes (l2 only)."""
    G = Y.shape[0]
    knn = tuple(int(k) for k in cfg.knn)
    keep_n = max(500, 5 * max(knn))
    rng = np.random.default_rng(cfg.seed)
    rows = []

    def add(found, subset, n):
        rows.extend(dict(representation=r, knn=k, subset=subset, n_genes=n, T=t)
                    for (r, k), t in found.items())

    if cfg.distance == "l2":
        orders = {r: neighbour_order(distance_matrix(X, n_jobs), keep_n)
                  for r, X in representations.items()}
        add(evaluate(orders, np.arange(G), Y, knn), -1, G)
        size = max(max(knn) + 2, int(round(cfg.frac * G)))
        subsets = [np.sort(rng.choice(G, size=min(size, G), replace=False))
                   for _ in range(int(cfg.n_subsets))]
        done = Parallel(n_jobs=n_jobs)(delayed(evaluate)(orders, idx, Y, knn) for idx in subsets)
        for i, (idx, found) in enumerate(zip(subsets, done)):
            add(found, i, idx.size)
        return rows
    size = min(int(cfg.elastic_genes), G)
    n_subsets = 1 if size == G else int(cfg.elastic_subsets)
    for i in range(n_subsets):
        idx = np.sort(rng.choice(G, size=size, replace=False))
        orders = {r: neighbour_order(distance_matrix(X[idx], n_jobs), keep_n)
                  for r, X in representations.items()}
        add(evaluate(orders, np.arange(size), Y[idx], knn), i, size)
    return rows


def compare_scores(scores: pd.DataFrame, dim: str, distance: str) -> list:
    rows = []
    for rep, base in BASELINES[dim]:
        per_knn = []
        for k, g in scores.groupby("knn"):
            table = g.pivot(index="subset", columns="representation", values="T")
            diff = table[rep] - table[base]
            full = float(diff.loc[-1]) if -1 in diff.index else np.nan
            sub = diff[diff.index >= 0].to_numpy(dtype=float)
            low, high = (np.percentile(sub, [2.5, 97.5]) if distance == "l2"
                         else (sub.min(), sub.max()))
            mean = float(np.mean(sub))
            per_knn.append(dict(knn=int(k), representation=rep, baseline=base,
                                difference_all_genes=full, mean_difference=mean, low=float(low),
                                high=float(high), interval="95% percentile" if distance == "l2"
                                else "range", n_subsets=int(sub.size), positive=bool(low > 0)))
        same = len({np.sign(r["mean_difference"]) for r in per_knn}) == 1
        for r in per_knn:
            rows.append(dict(r, same_direction_all_knn=same, improvement=r["positive"] and same))
    return rows


# ============================================================================== run
def run(dataset: str, tool: str, output: str, given: dict, lineages=None, go_dir: str = GO_ROOT,
        n_jobs: int = 1, **cfg) -> dict:
    config = ChromatinConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "portrait_run", given)
    label_dir = runs.stage_dir(output, dataset, "gene_labels", chain[:3])
    por_dir = runs.stage_dir(output, dataset, "portraits", chain)
    scale = runs.read_config(por_dir)["normalization"]["scale"]
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = runs.set_files(por_dir, dataset, tool, codes)
    if not files:
        raise FileNotFoundError(f"no portrait set in {por_dir} for {dataset}/{tool}")
    resources = GOResources.load(root=go_dir)
    distance = make_distance(config.distance, n_points=config.n_points, symmetrize=config.symmetrize,
                             n_jobs=n_jobs, verbose=False)
    matrix = lambda X, jobs: distance.matrix(X, n_jobs=jobs)
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=asdict(config), go=resources.info())
    timestamp = datetime.now().isoformat(timespec="seconds")
    score_rows, comparison_rows, axis_q = [], [], {}
    for f in files:
        sid = os.path.basename(f)[:-len(".h5ad")]
        code, dim = runs.split_set(sid)
        if dim not in REPRESENTATIONS:
            continue
        label_path = os.path.join(label_dir, f"{code}.h5ad")
        if code not in axis_q:
            axis_q[code] = axis_qvalues(ad.read_h5ad(label_path).obs)
        s = load_set(f)
        dynamic = dynamic_axes(s["genes"], ["E"], axis_q[code], config.axis_alpha)[:, 0]
        arms, keep = build_representations(s["Z"][dynamic], s["modalities"], REPRESENTATIONS[dim], scale)
        genes = s["genes"][dynamic][keep].tolist()
        rows, Y, terms = term_matrix(resources, universe(label_path, dim), genes, config)
        base = dict(code=code, set=sid, dataset=dataset, tool=tool, dim=dim,
                    distance=config.distance, timestamp=timestamp)
        if len(rows) <= max(config.knn) + 1 or not terms:
            print(f"{sid}: {len(rows)} annotated E-dynamic genes, {len(terms)} terms, skipped")
            continue
        arms = {r: X[rows] for r, X in arms.items()}
        found = pd.DataFrame(score_set(arms, Y, config, matrix, n_jobs))
        score_rows += [dict(base, n_terms=len(terms), **r) for r in found.to_dict("records")]
        comparisons = compare_scores(found, dim, config.distance)
        comparison_rows += [dict(base, n_genes=len(rows), n_terms=len(terms), **r) for r in comparisons]
        print(f"{sid}: {len(rows)} genes, {len(terms)} terms, "
              f"{sum(r['improvement'] for r in comparisons)} improved comparisons of {len(comparisons)}")
    if not score_rows:
        raise ValueError(f"no set of {dataset}/{tool} had enough annotated E-dynamic genes")
    keep_codes = None if codes is None else list(codes)
    write_table(os.path.join(out_dir, SCORES), pd.DataFrame(score_rows), dataset, tool, SCORE_COLUMNS,
                codes=keep_codes)
    write_table(os.path.join(out_dir, COMPARISONS), pd.DataFrame(comparison_rows), dataset, tool,
                COMPARISON_COLUMNS, codes=keep_codes)
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, scores=score_rows, comparisons=comparison_rows)


if __name__ == "__main__":
    d = ChromatinConfig()
    p = argparse.ArgumentParser(description="Does chromatin improve recovery of GO annotations?")
    runs.add_common_args(p, "portrait_run")
    p.add_argument("--distance", choices=("l2", "elastic"), default=d.distance)
    p.add_argument("--knn", type=int, nargs="+", default=list(d.knn))
    p.add_argument("--n-subsets", type=int, default=d.n_subsets)
    p.add_argument("--frac", type=float, default=d.frac)
    p.add_argument("--elastic-subsets", type=int, default=d.elastic_subsets)
    p.add_argument("--elastic-genes", type=int, default=d.elastic_genes)
    p.add_argument("--axis-alpha", type=float, default=d.axis_alpha)
    p.add_argument("--min-term-size", type=int, default=d.min_term_size)
    p.add_argument("--max-term-size", type=int, default=d.max_term_size)
    p.add_argument("--min-term-genes", type=int, default=d.min_term_genes)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--go-dir", default=GO_ROOT)
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, go_dir=a.go_dir,
            n_jobs=a.n_jobs, distance=a.distance, knn=tuple(a.knn), n_subsets=a.n_subsets,
            frac=a.frac, elastic_subsets=a.elastic_subsets, elastic_genes=a.elastic_genes,
            axis_alpha=a.axis_alpha, min_term_size=a.min_term_size, max_term_size=a.max_term_size,
            min_term_genes=a.min_term_genes, seed=a.seed)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
