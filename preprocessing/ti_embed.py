from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc

try:
    from . import ti_utils as tu
except ImportError:              # run as a script: python preprocessing/ti_embed.py
    import ti_utils as tu

EMBED_DEFAULTS = dict(
    n_top_genes=2000,
    n_pcs=50,
    neighbor_pcs=20,
    n_neighbors=15,
    dm_components=10,
    seed=42,
)

ROOT_DEFAULTS = dict(
    root_set_size=30,
)


def _celltype_order(rna, key: str) -> tuple[str, ...]:
    """Cell-type labels of ``rna.obs[key]``, in category order if categorical."""
    ct = rna.obs[key]
    order = (list(ct.cat.categories) if hasattr(ct, "cat")
             else sorted(ct.astype(str).unique()))
    return tuple(str(c) for c in order)


def _embed(cfg: dict) -> None:
    """
    Build the embedding.

    Parameters
    ----------
    cfg
        Configuration dictionary: ``out`` (folder holding ``rna.h5ad``, also
        the output folder), ``celltype_key`` and the keys of `EMBED_DEFAULTS`.

    Returns
    -------
    Nothing. Writes ``rna_embedded.h5ad`` with ``obsm['X_pca']``,
    ``obsm['X_diffmap']``, ``obsm['X_umap']`` and ``var['highly_variable']``,
    and the figure ``embedding.png``.
    """
    seed = cfg["seed"]
    rna = tu.read_h5ad("rna.h5ad", cfg)
    if cfg["celltype_key"] not in rna.obs:
        raise KeyError(f"rna.obs has no column {cfg['celltype_key']!r}; "
                       f"available: {list(rna.obs.columns)}")

    # seurat_v3 models raw counts; the default "seurat" flavor expects log data
    sc.pp.highly_variable_genes(rna, n_top_genes=cfg["n_top_genes"],
                                flavor="seurat_v3", layer="counts")
    tu.log(f"highly variable genes: {int(rna.var['highly_variable'].sum())}")

    sc.pp.pca(rna, n_comps=cfg["n_pcs"], use_highly_variable=True, random_state=seed)
    var_ratio = rna.uns["pca"]["variance_ratio"]
    tu.log(f"PCA {cfg['n_pcs']} comps, cumulative variance explained "
           f"{var_ratio.sum():.1%}; PC1 {var_ratio[0]:.1%}")

    sc.pp.neighbors(rna, n_neighbors=cfg["n_neighbors"], n_pcs=cfg["neighbor_pcs"],
                    random_state=seed)
    sc.tl.diffmap(rna, n_comps=cfg["dm_components"], random_state=seed)
    sc.tl.umap(rna, random_state=seed)

    rna.uns["embedding"] = {k: str(cfg[k]) for k in EMBED_DEFAULTS}
    rna.write_h5ad(os.path.join(cfg["out"], "rna_embedded.h5ad"))
    tu.log(f"wrote {os.path.join(cfg['out'], 'rna_embedded.h5ad')}")

    tu.save_fig(_plot_embedding(rna, cfg), "embedding.png", cfg)


def _plot_embedding(rna, cfg: dict):
    """
    UMAP coloured by annotated cell type, diffusion components 1-2, PCA scree.

    Cell types are taken from ``rna.obs[cfg['celltype_key']]`` in the order of
    its categories, so every annotated cell is drawn whatever the dataset.
    """
    key = cfg["celltype_key"]
    pcfg = dict(cfg, celltype_order=_celltype_order(rna, key))

    tu.style()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    tu.scatter_embedding(axes[0], rna, None, categorical=True, cfg=pcfg,
                         celltype_key=key, title="UMAP, annotated cell types")
    tu.panel_letter(axes[0], "a")
    # diffusion components 1-2: DC0 is the trivial constant component
    dm = rna.obsm["X_diffmap"]
    cols = tu.celltype_colors(pcfg)
    for c in pcfg["celltype_order"]:
        m = (rna.obs[key].astype(str) == c).to_numpy()
        if m.any():
            axes[1].scatter(dm[m, 1], dm[m, 2], s=4, c=cols[c], linewidths=0, rasterized=True)
    axes[1].set_xlabel("DC1"), axes[1].set_ylabel("DC2")
    axes[1].set_xticks([]), axes[1].set_yticks([])
    axes[1].set_title("diffusion map")
    tu.panel_letter(axes[1], "b")
    var_ratio = rna.uns["pca"]["variance_ratio"]
    axes[2].plot(np.arange(1, len(var_ratio) + 1), 100 * var_ratio, marker="o", ms=2.5,
                 color=tu.FOCAL, lw=0.8)
    axes[2].set_xlabel("principal component"), axes[2].set_ylabel("variance explained (%)")
    axes[2].margins(0.04)
    tu.panel_letter(axes[2], "c")
    return fig


def _root(cfg: dict) -> None:
    """
    Choose the initial state: one root cell for Palantir, a root set for CellRank.

    Cells of ``cfg["root_celltype"]`` are scored on the known root markers of
    ``cfg["dataset"]`` (``ti_utils.ROOT_MARKERS``). The root set is the
    ``cfg["root_set_size"]`` highest-scoring cells; the root cell is the
    highest-scoring cell, and is therefore part of the set.

    Parameters
    ----------
    cfg
        Configuration dictionary: ``out`` (folder holding
        ``rna_embedded.h5ad``, also the output folder), ``dataset``,
        ``celltype_key``, ``root_celltype``, ``root_set_size``, ``seed``.

    Returns
    -------
    Nothing. Writes ``root.json`` (root cell, root set, markers used, score
    summary) and the figure ``root.png``.
    """
    rna = tu.read_h5ad("rna_embedded.h5ad", cfg)
    key = cfg["celltype_key"]
    if key not in rna.obs:
        raise KeyError(f"rna.obs has no column {key!r}; available: {list(rna.obs.columns)}")
    ct = rna.obs[key].astype(str)
    if cfg["root_celltype"] not in set(ct):
        raise ValueError(f"root cell type {cfg['root_celltype']!r} not in obs[{key!r}]; "
                         f"available: {list(_celltype_order(rna, key))}")

    known = tu.ROOT_MARKERS[cfg["dataset"]]
    markers = [m for m in known if m in rna.var_names]
    absent = sorted(set(known) - set(markers))
    if absent:
        tu.log(f"  WARNING root markers absent from the data: {absent}")
    if not markers:
        raise ValueError(f"none of the {cfg['dataset']!r} root markers {known} are in the data")
    tu.log(f"root markers ({cfg['dataset']}): {markers}")
    sc.tl.score_genes(rna, markers, score_name="root_score", random_state=cfg["seed"])

    in_type = (ct == cfg["root_celltype"]).to_numpy()
    if in_type.sum() < cfg["root_set_size"]:
        raise RuntimeError(f"{cfg['root_celltype']!r} has {int(in_type.sum())} cells, "
                           f"fewer than root_set_size={cfg['root_set_size']}")
    score = rna.obs["root_score"][in_type].sort_values(ascending=False)
    root_set = [str(b) for b in score.index[:cfg["root_set_size"]]]
    root = root_set[0]
    tu.log(f"root cell {root}: score {score.iloc[0]:.3f}; root set of {len(root_set)} cells, "
           f"scores {score.iloc[cfg['root_set_size'] - 1]:.3f}-{score.iloc[0]:.3f} "
           f"(cluster median {score.median():.3f})")

    payload = dict(root=root, root_set=root_set, dataset=cfg["dataset"],
                   celltype_key=key, root_celltype=cfg["root_celltype"],
                   root_markers=markers, root_markers_absent=absent,
                   root_set_size=cfg["root_set_size"], seed=cfg["seed"],
                   score_root=float(score.iloc[0]),
                   score_set_min=float(score.iloc[cfg["root_set_size"] - 1]),
                   score_cluster_median=float(score.median()),
                   direction_source="progenitor marker biology")
    tu.write_json(payload, "root.json", cfg)

    tu.save_fig(_plot_root(rna, root, root_set, cfg), "root.png", cfg)


def _plot_root(rna, root: str, root_set: list[str], cfg: dict):
    """UMAP by cell type with the root set and root cell marked; root marker score."""
    key = cfg["celltype_key"]
    pcfg = dict(cfg, celltype_order=_celltype_order(rna, key))

    tu.style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    ax = axes[0]
    tu.scatter_embedding(ax, rna, None, categorical=True, cfg=pcfg, celltype_key=key, s=3)
    tu.mark_cells(ax, rna, root_set, marker="o", s=18)
    tu.mark_cells(ax, rna, [root], marker="*", s=120)
    tu.panel_letter(ax, "a")
    ax = axes[1]
    im = tu.scatter_embedding(ax, rna, rna.obs["root_score"].to_numpy(), cmap="magma",
                              title="progenitor marker score", cfg=pcfg)
    fig.colorbar(im, ax=ax, fraction=0.046)
    tu.panel_letter(ax, "b")
    return fig


STAGES = {"embed": _embed, "root": _root}


if __name__ == "__main__":
    d, r = EMBED_DEFAULTS, ROOT_DEFAULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=list(STAGES) + ["all"],
                        help="stage to run (default: all)")
    parser.add_argument("--out", type=str, required=True,
                        help="folder holding rna.h5ad; outputs are written there")
    parser.add_argument("--celltype-key", type=str, default="celltype",
                        help="obs column holding the cell-type labels (default: celltype)")
    parser.add_argument("--seed", type=int, default=d["seed"],
                        help=f"random seed (default: {d['seed']})")

    g = parser.add_argument_group("embed")
    g.add_argument("--n-top-genes", type=int, default=d["n_top_genes"],
                   help=f"highly variable genes (default: {d['n_top_genes']})")
    g.add_argument("--n-pcs", type=int, default=d["n_pcs"],
                   help=f"principal components computed (default: {d['n_pcs']})")
    g.add_argument("--neighbor-pcs", type=int, default=d["neighbor_pcs"],
                   help=f"principal components used for the kNN graph "
                        f"(default: {d['neighbor_pcs']})")
    g.add_argument("--n-neighbors", type=int, default=d["n_neighbors"],
                   help=f"neighbours in the kNN graph (default: {d['n_neighbors']})")
    g.add_argument("--dm-components", type=int, default=d["dm_components"],
                   help=f"diffusion components (default: {d['dm_components']})")

    g = parser.add_argument_group("root")
    g.add_argument("--dataset", type=str, default=None, choices=list(tu.ROOT_MARKERS),
                   help="dataset whose known root markers (ti_utils.ROOT_MARKERS) are used")
    g.add_argument("--root-celltype", type=str, default=None,
                   help="cell type the trajectory starts from")
    g.add_argument("--root-set-size", type=int, default=r["root_set_size"],
                   help=f"cells in the root set (default: {r['root_set_size']})")
    args = parser.parse_args()

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if "embed" in stages and args.neighbor_pcs > args.n_pcs:
        parser.error(f"--neighbor-pcs {args.neighbor_pcs} exceeds --n-pcs {args.n_pcs}")
    if "root" in stages:
        missing = [f for f, v in (("--dataset", args.dataset),
                                  ("--root-celltype", args.root_celltype)) if v is None]
        if missing:
            parser.error(f"the root stage requires {' and '.join(missing)}")
        if args.root_set_size < 1:
            parser.error("--root-set-size must be at least 1")

    cfg = dict(out=args.out, celltype_key=args.celltype_key, seed=args.seed,
               n_top_genes=args.n_top_genes, n_pcs=args.n_pcs,
               neighbor_pcs=args.neighbor_pcs, n_neighbors=args.n_neighbors,
               dm_components=args.dm_components,
               dataset=args.dataset, root_celltype=args.root_celltype,
               root_set_size=args.root_set_size)
    np.random.seed(cfg["seed"])
    os.makedirs(cfg["out"], exist_ok=True)
    for name in stages:
        tu.log(f"=== stage {name} ===")
        STAGES[name](cfg)
