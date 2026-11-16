"""
S6 -- clustering the genes of each portrait set on a precomputed distance.

    ward       hierarchical, Ward linkage          sweeps k           Euclidean distances only (l2)
    average    hierarchical, average linkage       sweeps k           any distance
    complete   hierarchical, complete linkage      sweeps k           any distance
    kmedoids   FasterPAM                           sweeps k           any distance
    leiden     Leiden on a kNN graph               sweeps resolution  any distance

Ward on the precomputed l2 matrix is exactly Ward on the stacked portrait vectors (l2 is
Euclidean), so no PCA step is needed. One selection rule for every technique: sweep the
parameter, keep values whose smallest cluster has >= min_cluster_size genes, take the best
silhouette on the distance (fallback, recorded: best silhouette).

Each cluster is summarised by its medoid gene. With the elastic distance, --phases aligns every
member to its medoid: phase_shift > 0 means the gene runs the medoid's shape later along u.

Outputs: <output>/<dataset>/clusters/<...>/<distance run>/<cluster run>/
    <set>.h5ad          obs = cluster, is_medoid (+ phase_shift); uns = method, parameter,
                        scores, medoids, linkage
    gene_sets/<set>.gmt, gene_sets/<set>_universe.txt   for enrichment.py
    clusters.tsv, config.json

    python clustering.py --dataset share_seq --tool palantir --method ward
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import anndata as ad
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

import runs
from lineage import fmt, write_config
from lineage_fit import MODALITIES, write_table

STAGE = "clusters"
TABLE = "clusters.tsv"
TABLE_COLUMNS = ["code", "set", "dataset", "tool", "dim", "status", "reasons", "n_genes", "method",
                 "param", "k", "silhouette", "sizes", "medoids", "n_universe", "timestamp"]


# ================================================================ techniques
class ClusteringMethod(ABC):
    name: str = ""
    param_name: str = "k"

    @abstractmethod
    def candidates(self, cfg: "ClusteringConfig", n_genes: int) -> list:
        """Parameter values swept by the selection rule."""

    @abstractmethod
    def labels(self, D: np.ndarray, param, seed: int = 0) -> np.ndarray:
        """Integer labels (any values) for a (G, G) distance matrix."""

    def tree(self, D: np.ndarray):
        return None


class Hierarchical(ClusteringMethod):
    param_name = "k"

    def __init__(self, linkage_method: str = "average", euclidean: bool = False):
        if linkage_method in ("ward", "centroid", "median") and not euclidean:
            raise ValueError(f"{linkage_method!r} linkage needs a Euclidean distance (l2)")
        self.linkage_method = linkage_method
        self.name = linkage_method

    def candidates(self, cfg, n_genes):
        return list(range(cfg.k_min, min(cfg.k_max, n_genes - 1) + 1))

    def tree(self, D):
        return linkage(squareform(D, checks=False), method=self.linkage_method)

    def labels(self, D, param, seed=0):
        return fcluster(self.tree(D), int(param), criterion="maxclust")


class KMedoids(ClusteringMethod):
    """FasterPAM (Schubert & Rousseeuw) from the `kmedoids` package; best of `n_init` starts."""
    name = "kmedoids"

    def __init__(self, n_init: int = 5):
        self.n_init = n_init

    def candidates(self, cfg, n_genes):
        return list(range(cfg.k_min, min(cfg.k_max, n_genes - 1) + 1))

    def labels(self, D, param, seed=0):
        import kmedoids
        D = np.ascontiguousarray(D, dtype=np.float64)
        best = None
        for r in range(self.n_init):
            res = kmedoids.fasterpam(D, int(param), random_state=seed + r, n_cpu=1)
            if best is None or res.loss < best.loss:
                best = res
        return np.asarray(best.labels, dtype=int) + 1


class Leiden(ClusteringMethod):
    """Leiden (RB configuration, resolution swept) on a symmetric kNN graph of the distance;
    edge weights exp(-d_ij^2 / (s_i s_j)), s_i = distance to the n_neighbors-th neighbour."""
    name = "leiden"
    param_name = "resolution"

    def __init__(self, n_neighbors: int = 15):
        self.n_neighbors = n_neighbors

    def candidates(self, cfg, n_genes):
        return [float(r) for r in np.round(np.logspace(np.log10(cfg.res_min), np.log10(cfg.res_max),
                                                       int(cfg.n_res)), 4)]

    def graph(self, D):
        import igraph as ig
        G = D.shape[0]
        k = max(1, min(self.n_neighbors, G - 1))
        order = np.argsort(D, axis=1)[:, 1:k + 1]
        sigma = np.maximum(D[np.arange(G), order[:, -1]], 1e-12)
        W = {}
        for i in range(G):
            for j in order[i]:
                a, b = (i, int(j)) if i < j else (int(j), i)
                W[(a, b)] = max(W.get((a, b), 0.0), float(np.exp(-D[i, j] ** 2 / (sigma[i] * sigma[j]))))
        g = ig.Graph(n=G, edges=list(W), directed=False)
        g.es["weight"] = list(W.values())
        return g

    def labels(self, D, param, seed=0):
        import leidenalg
        part = leidenalg.find_partition(self.graph(D), leidenalg.RBConfigurationVertexPartition,
                                        weights="weight", resolution_parameter=float(param), seed=seed)
        return np.asarray(part.membership, dtype=int) + 1


METHODS = ("ward", "average", "complete", "kmedoids", "leiden")


# =================================================================== config
@dataclass
class ClusteringConfig:
    method: str = "ward"
    k_min: int = 2
    k_max: int = 15
    res_min: float = 0.1          # leiden only
    res_max: float = 10.0
    n_res: int = 13
    n_neighbors: int = 15
    kmedoids_n_init: int = 5
    min_cluster_size: int = 10
    seed: int = 0

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if not 2 <= int(self.k_min) <= int(self.k_max):
            raise ValueError(f"need 2 <= k_min <= k_max, got {self.k_min}, {self.k_max}")

    def settings(self) -> dict:
        d = dict(method=self.method, min_cluster_size=int(self.min_cluster_size), seed=int(self.seed))
        if self.method == "leiden":
            d.update(res_min=float(self.res_min), res_max=float(self.res_max), n_res=int(self.n_res),
                     n_neighbors=int(self.n_neighbors))
        else:
            d.update(k_min=int(self.k_min), k_max=int(self.k_max))
        if self.method == "kmedoids":
            d["n_init"] = int(self.kmedoids_n_init)
        return d


def config_from_settings(s: dict) -> ClusteringConfig:
    """ClusteringConfig back from the `config` block of a cluster run's config.json."""
    s = dict(s)
    if "n_init" in s:
        s["kmedoids_n_init"] = s.pop("n_init")
    return ClusteringConfig(**s)


def make_method(cfg: ClusteringConfig, euclidean: bool = False) -> ClusteringMethod:
    if cfg.method in ("ward", "average", "complete"):
        return Hierarchical(cfg.method, euclidean)
    if cfg.method == "kmedoids":
        return KMedoids(cfg.kmedoids_n_init)
    return Leiden(cfg.n_neighbors)


def run_name(c: ClusteringConfig) -> str:
    """e.g. ward_k2-15_min10_seed0, leiden_res0.1-10x13_nn15_min10_seed0, kmedoids_k2-15_init5_..."""
    if c.method == "leiden":
        par = f"res{fmt(float(c.res_min))}-{fmt(float(c.res_max))}x{int(c.n_res)}_nn{int(c.n_neighbors)}"
    else:
        par = f"k{int(c.k_min)}-{int(c.k_max)}"
        if c.method == "kmedoids":
            par += f"_init{int(c.kmedoids_n_init)}"
    return f"{c.method}_{par}_min{int(c.min_cluster_size)}_seed{int(c.seed)}"


# =================================================================== result
@dataclass
class ClusteringResult:
    genes: pd.Index
    labels: np.ndarray               # 1..k, largest cluster first
    k: int
    method: str
    param_name: str
    param: float
    scores: pd.DataFrame             # param, n_clusters, silhouette, min_size, eligible
    medoids: dict                    # cluster -> gene
    linkage: np.ndarray | None = None
    phase_shift: pd.Series | None = None
    notes: list = field(default_factory=list)

    @property
    def clusters(self) -> list:
        return sorted(np.unique(self.labels).tolist())

    def members(self, cluster) -> list:
        return self.genes[self.labels == cluster].tolist()

    def anndata(self) -> ad.AnnData:
        obs = pd.DataFrame(index=self.genes)
        obs["cluster"] = pd.Categorical([str(c) for c in self.labels],
                                        categories=[str(c) for c in self.clusters])
        obs["is_medoid"] = obs.index.isin(list(self.medoids.values()))
        if self.phase_shift is not None:
            obs["phase_shift"] = self.phase_shift.reindex(obs.index).to_numpy()
        a = ad.AnnData(obs=obs)
        entry = dict(method=self.method, param_name=self.param_name, param=float(self.param),
                     k=int(self.k), scores={c: self.scores[c].to_numpy() for c in self.scores.columns},
                     medoids={str(c): g for c, g in self.medoids.items()}, notes="; ".join(self.notes))
        if self.linkage is not None:
            entry["linkage"] = self.linkage
        a.uns["clustering"] = entry
        return a


def load_clusters(path: str) -> dict:
    a = ad.read_h5ad(path)
    c = a.uns["clustering"]
    return dict(genes=pd.Index(a.obs_names).astype(str),
                labels=a.obs["cluster"].astype(str).astype(int).to_numpy(), method=str(c["method"]),
                param=float(c["param"]), k=int(c["k"]), param_name=str(c["param_name"]),
                medoids={int(k): str(v) for k, v in c["medoids"].items()},
                scores=pd.DataFrame({k: np.asarray(v) for k, v in c["scores"].items()}),
                linkage=np.asarray(c["linkage"]) if "linkage" in c else None, obs=a.obs.copy())


# =============================================================== clustering
class PortraitClustering:
    def __init__(self, config: ClusteringConfig | None = None, euclidean: bool = False,
                 verbose: bool = True):
        self.cfg = config or ClusteringConfig()
        self.method = make_method(self.cfg, euclidean)
        self.verbose = verbose

    def fit(self, D, genes, param=None) -> ClusteringResult:
        """Cluster on a (G, G) distance; `param` forces k (or the resolution for Leiden)."""
        cfg, method = self.cfg, self.method
        D = np.asarray(D, dtype=np.float64)
        genes = pd.Index(genes).astype(str)
        G = D.shape[0]
        if G < 3:
            raise ValueError(f"need at least 3 genes to cluster, got {G}")
        values = [param] if param is not None else method.candidates(cfg, G)
        rows, labelings = [], {}
        for v in values:
            lab = method.labels(D, v, seed=cfg.seed)
            n_found = len(np.unique(lab))
            sizes = np.unique(lab, return_counts=True)[1]
            sil = silhouette_score(D, lab, metric="precomputed") if 1 < n_found < G else np.nan
            rows.append({method.param_name: v, "n_clusters": n_found, "silhouette": sil,
                         "min_size": int(sizes.min()),
                         "eligible": bool(sizes.min() >= cfg.min_cluster_size)})
            labelings[v] = lab
        scores = pd.DataFrame(rows)
        notes = []
        if param is not None:
            chosen = param
        else:
            pool = scores[scores.eligible & scores.silhouette.notna()]
            if pool.empty:
                pool = scores[scores.silhouette.notna()]
                note = (f"{method.name}: no {method.param_name} gives clusters of >= "
                        f"{cfg.min_cluster_size} genes; chosen by silhouette alone")
                warnings.warn(note)
                notes.append(note)
            if pool.empty:
                raise ValueError(f"{method.name}: no {method.param_name} produced 2 or more clusters")
            chosen = pool.loc[pool.silhouette.idxmax(), method.param_name]
        labels = _relabel_by_size(labelings[chosen])
        medoids = {}
        for c in np.unique(labels):
            idx = np.flatnonzero(labels == c)
            medoids[int(c)] = genes[idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]]
        k = len(np.unique(labels))
        return ClusteringResult(genes, labels, k, method.name, method.param_name, chosen, scores,
                                medoids, method.tree(D), notes=notes)

    def phases(self, X, result: ClusteringResult, distance, n_jobs: int = 1) -> pd.Series:
        """Align each member to its medoid: phase_shift = mean_t (gamma*(t) - t); 0 for medoids."""
        from joblib import Parallel, delayed
        pos = {g: i for i, g in enumerate(result.genes)}
        jobs = [(pos[result.medoids[int(c)]], i) for i, c in enumerate(result.labels)]
        vals = Parallel(n_jobs=n_jobs)(delayed(_phase)(X[mi], X[gi], distance, mi == gi)
                                       for mi, gi in jobs)
        result.phase_shift = pd.Series(vals, index=result.genes, name="phase_shift")
        return result.phase_shift


def _phase(x_medoid, x_gene, distance, same: bool) -> float:
    if same:
        return 0.0
    gam = distance.align(x_medoid, x_gene)
    return float(np.mean(gam - np.linspace(0.0, 1.0, len(gam))))


def _relabel_by_size(labels) -> np.ndarray:
    """Clusters renumbered 1..k from largest to smallest, for stable reading across figures."""
    ids, counts = np.unique(labels, return_counts=True)
    order = ids[np.argsort(-counts, kind="mergesort")]
    mapping = {old: new for new, old in enumerate(order, start=1)}
    return np.array([mapping[l] for l in labels])


# ================================================================ gene sets
def universe(label_path: str, dim: str) -> list:
    """Genes of the lineage with at least one tested axis, in this set's dimension: the
    background against which the clustered genes were selected."""
    obs = ad.read_h5ad(label_path).obs
    state = np.column_stack([obs[f"state_{m}"].astype(str).to_numpy() for m in MODALITIES])
    tested = np.isin(state, ("tested", "flat", "dynamic")).any(axis=1)
    link = obs["has_enhancer_link"].to_numpy(dtype=bool)
    in_dim = link if dim == "3d" else ~link if dim == "2d" else np.ones_like(link)
    return obs.index[tested & in_dim].astype(str).tolist()


def write_gene_sets(folder: str, sid: str, res: ClusteringResult, background: list) -> None:
    os.makedirs(folder, exist_ok=True)
    missing = set(res.genes) - set(background)
    if missing:
        raise ValueError(f"{sid}: {len(missing)} clustered genes are not in the universe")
    with open(os.path.join(folder, f"{sid}.gmt"), "w") as f:
        for c in res.clusters:
            f.write("\t".join([f"{sid}_cluster{c}", f"medoid={res.medoids[c]}"]
                              + res.members(c)) + "\n")
    with open(os.path.join(folder, f"{sid}_universe.txt"), "w") as f:
        f.write("\n".join(background) + "\n")


# ====================================================================== run
def run(dataset: str, tool: str, output: str, given: dict, lineages=None, phases: bool = False,
        n_jobs: int = 1, **cfg) -> dict:
    from datetime import datetime
    from distances import load_distance, make_distance
    from portraits import load_set

    config = ClusteringConfig(**cfg)
    chain = runs.resolve_chain(output, dataset, "distance_run", given)
    dist_dir = runs.stage_dir(output, dataset, "distances", chain)
    dcfg = runs.read_config(dist_dir)
    euclidean = bool(dcfg["distance"]["is_euclidean"])
    make_method(config, euclidean)                    # fail early: ward on a non-Euclidean distance
    por_dir = runs.stage_dir(output, dataset, "portraits", chain[:4])
    label_dir = runs.stage_dir(output, dataset, "gene_labels", chain[:3])
    name = run_name(config)
    out_dir = runs.stage_dir(output, dataset, STAGE, chain + [name])
    codes = runs.wanted_codes(dataset, tool, lineages)
    files = runs.set_files(dist_dir, dataset, tool, codes, suffix=".npz")
    if not files:
        raise FileNotFoundError(f"no distance matrix in {dist_dir} for {dataset}/{tool}")
    if phases and dcfg["config"]["distance"] != "elastic":
        raise ValueError("--phases needs the elastic distance")
    runs.clear_outputs(out_dir, dataset, tool, codes)
    write_config(out_dir, stage=STAGE, run=name, dataset=dataset, tool=tool,
                 upstream=dict(zip(runs.CHAIN, chain)), config=config.settings(),
                 distance=dcfg["distance"])
    timestamp = datetime.now().isoformat(timespec="seconds")
    clusterer = PortraitClustering(config, euclidean)
    rows = []
    for f in files:
        sid = os.path.basename(f)[:-len(".npz")]
        code, dim = runs.split_set(sid)
        D, genes = load_distance(f)
        row = dict(code=code, set=sid, dataset=dataset, tool=tool, dim=dim, n_genes=len(genes),
                   method=config.method, timestamp=timestamp)
        if len(genes) < max(3, 2 * config.min_cluster_size):
            row.update(status="skipped", reasons=f"{len(genes)} genes < 2 x min_cluster_size")
            rows.append(row)
            print(f"{sid}: {len(genes)} genes, skipped")
            continue
        res = clusterer.fit(D, genes)
        if phases:
            s = load_set(os.path.join(por_dir, f"{sid}.h5ad"))
            dist = make_distance("elastic", n_points=int(dcfg["config"]["n_points"]), n_jobs=n_jobs)
            clusterer.phases(s["X"], res, dist, n_jobs=n_jobs)
        os.makedirs(out_dir, exist_ok=True)
        a = res.anndata()
        a.uns.update(code=code, set=sid, dim=dim, runs=dict(zip(runs.CHAIN, chain + [name])))
        a.write_h5ad(os.path.join(out_dir, f"{sid}.h5ad"), compression="gzip")
        bg = universe(os.path.join(label_dir, f"{code}.h5ad"), dim)
        write_gene_sets(os.path.join(out_dir, "gene_sets"), sid, res, bg)
        sil = res.scores.loc[res.scores[res.param_name] == res.param, "silhouette"].iloc[0]
        sizes = np.bincount(res.labels)[1:].tolist()
        row.update(status="clustered", reasons="; ".join(res.notes), param=res.param, k=res.k,
                   silhouette=round(float(sil), 4), sizes=",".join(map(str, sizes)),
                   medoids=",".join(res.medoids[c] for c in res.clusters), n_universe=len(bg))
        rows.append(row)
        par = "" if res.param_name == "k" else f"{res.param_name} {res.param}, "
        print(f"{sid}: {config.method}, {par}k {res.k}, silhouette {sil:.3f}, sizes {sizes}")
    write_table(os.path.join(out_dir, TABLE), pd.DataFrame(rows), dataset, tool, TABLE_COLUMNS,
                codes=None if codes is None else list(codes))
    print(f"wrote {out_dir}")
    return dict(out_dir=out_dir, rows=rows)


if __name__ == "__main__":
    d = ClusteringConfig()
    p = argparse.ArgumentParser(description="S6 clustering of portraits on a distance run")
    runs.add_common_args(p, "distance_run")
    p.add_argument("--method", default=d.method, choices=METHODS)
    p.add_argument("--k-min", type=int, default=d.k_min)
    p.add_argument("--k-max", type=int, default=d.k_max)
    p.add_argument("--res-min", type=float, default=d.res_min)
    p.add_argument("--res-max", type=float, default=d.res_max)
    p.add_argument("--n-res", type=int, default=d.n_res)
    p.add_argument("--n-neighbors", type=int, default=d.n_neighbors)
    p.add_argument("--kmedoids-n-init", type=int, default=d.kmedoids_n_init)
    p.add_argument("--min-cluster-size", type=int, default=d.min_cluster_size)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--phases", action="store_true", help="phase shift to the medoid (elastic only)")
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    cfg = dict(method=a.method, k_min=a.k_min, k_max=a.k_max, res_min=a.res_min, res_max=a.res_max,
               n_res=a.n_res, n_neighbors=a.n_neighbors, kmedoids_n_init=a.kmedoids_n_init,
               min_cluster_size=a.min_cluster_size, seed=a.seed)
    try:
        run(a.dataset, a.tool, a.output, runs.given_runs(a), a.lineage, phases=a.phases,
            n_jobs=a.n_jobs, **cfg)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
