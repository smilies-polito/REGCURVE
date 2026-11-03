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


def _plot_embedding(rna, cfg: dict, root: str | None = None):
    """
    UMAP coloured by annotated cell type, diffusion components 1-2, PCA scree.

    With ``root`` given, the root cell is marked on the diffusion map.

    Cell types are taken from ``rna.obs[cfg['celltype_key']]`` in the order of
    its categories, so every annotated cell is drawn whatever the dataset.
    """
    key = cfg["celltype_key"]
    pcfg = dict(cfg, celltype_order=tu.celltype_order_from_data(rna, key))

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
    if root is not None:
        xy = dm[rna.obs_names.get_loc(root)]
        axes[1].scatter([xy[1]], [xy[2]], s=120, marker="*", facecolor="none",
                        edgecolor="black", linewidths=0.9)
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
    Choose the root cell both Palantir and CellRank start from.

    Cells of ``cfg["root_celltype"]`` are scored on the known root markers of
    ``cfg["dataset"]`` (``ti_utils.ROOT_MARKERS``); the root is the
    highest-scoring cell.

    Parameters
    ----------
    cfg
        Configuration dictionary: ``out`` (folder holding
        ``rna_embedded.h5ad``, also the output folder), ``dataset``,
        ``celltype_key``, ``root_celltype``, ``seed``.

    Returns
    -------
    Nothing. Writes ``root.json`` (root cell, markers used, score
    summary), the figure ``root.png``, and redraws ``embedding.png`` with the
    root marked on the diffusion map.
    """
    rna = tu.read_h5ad("rna_embedded.h5ad", cfg)
    key = cfg["celltype_key"]
    if key not in rna.obs:
        raise KeyError(f"rna.obs has no column {key!r}; available: {list(rna.obs.columns)}")
    ct = rna.obs[key].astype(str)
    if cfg["root_celltype"] not in set(ct):
        raise ValueError(f"root cell type {cfg['root_celltype']!r} not in obs[{key!r}]; "
                         f"available: {list(tu.celltype_order_from_data(rna, key))}")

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
    score = rna.obs["root_score"][in_type].sort_values(ascending=False)
    root = str(score.index[0])
    tu.log(f"root cell {root}: score {score.iloc[0]:.3f} "
           f"(cluster of {int(in_type.sum())} cells, median {score.median():.3f})")

    payload = dict(root=root, dataset=cfg["dataset"],
                   celltype_key=key, root_celltype=cfg["root_celltype"],
                   root_markers=markers, root_markers_absent=absent,
                   seed=cfg["seed"],
                   score_root=float(score.iloc[0]),
                   score_cluster_median=float(score.median()),
                   direction_source="progenitor marker biology")
    tu.write_json(payload, "root.json", cfg)

    tu.save_fig(_plot_root(rna, root, cfg), "root.png", cfg)
    # redraw embedding.png now that the root is known, to mark it on the diffusion map
    tu.save_fig(_plot_embedding(rna, cfg, root=root), "embedding.png", cfg)


def _plot_root(rna, root: str, cfg: dict):
    """UMAP by cell type with the root cell marked; root marker score."""
    key = cfg["celltype_key"]
    pcfg = dict(cfg, celltype_order=tu.celltype_order_from_data(rna, key))

    tu.style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    ax = axes[0]
    tu.scatter_embedding(ax, rna, None, categorical=True, cfg=pcfg, celltype_key=key, s=3)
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
    d = EMBED_DEFAULTS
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
    args = parser.parse_args()

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if "embed" in stages and args.neighbor_pcs > args.n_pcs:
        parser.error(f"--neighbor-pcs {args.neighbor_pcs} exceeds --n-pcs {args.n_pcs}")
    if "root" in stages:
        missing = [f for f, v in (("--dataset", args.dataset),
                                  ("--root-celltype", args.root_celltype)) if v is None]
        if missing:
            parser.error(f"the root stage requires {' and '.join(missing)}")

    cfg = dict(out=args.out, celltype_key=args.celltype_key, seed=args.seed,
               n_top_genes=args.n_top_genes, n_pcs=args.n_pcs,
               neighbor_pcs=args.neighbor_pcs, n_neighbors=args.n_neighbors,
               dm_components=args.dm_components,
               dataset=args.dataset, root_celltype=args.root_celltype)
    np.random.seed(cfg["seed"])
    os.makedirs(cfg["out"], exist_ok=True)
    for name in stages:
        tu.log(f"=== stage {name} ===")
        STAGES[name](cfg)
