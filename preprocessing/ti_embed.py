from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc

from . import ti_utils as tu

CFG = dict(
    tu.BASE_CFG,
    # embedding
    n_top_genes=2000,
    n_pcs=50,
    neighbor_pcs=20,
    n_neighbors=15,
    dm_components=10,
    root_celltype="RG, Astro, OPC",
    root_markers=("Sox2", "Pax6", "Hes5", "Fabp7", "Slc1a3", "Mki67", "Top2a", "Ccnd2"),
    root_set_size=30,
    seed = 42,
)
SEED = CFG["seed"]


def _embed(cfg: dict = CFG) -> None:
    """
    Build the embedding.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Nothing. Writes ``rna_embedded.h5ad`` with ``obsm['X_pca']``,
    ``obsm['X_diffmap']``, ``obsm['X_umap']`` and ``var['highly_variable']``,
    and the figure ``embedding.png``.
    """
    rna = tu.read_h5ad("rna.h5ad", cfg)

    # seurat_v3 models raw counts; the default "seurat" flavor expects log data
    sc.pp.highly_variable_genes(rna, n_top_genes=cfg["n_top_genes"],
                                flavor="seurat_v3", layer="counts")
    tu.log(f"highly variable genes: {int(rna.var['highly_variable'].sum())}")

    sc.pp.pca(rna, n_comps=cfg["n_pcs"], use_highly_variable=True, random_state=SEED)
    var_ratio = rna.uns["pca"]["variance_ratio"]
    tu.log(f"PCA {cfg['n_pcs']} comps, cumulative variance explained "
           f"{var_ratio.sum():.1%}; PC1 {var_ratio[0]:.1%}")

    sc.pp.neighbors(rna, n_neighbors=cfg["n_neighbors"], n_pcs=cfg["neighbor_pcs"], random_state=SEED)
    sc.tl.diffmap(rna, n_comps=cfg["dm_components"], random_state=SEED)
    sc.tl.umap(rna, random_state=SEED)

    rna.uns["embedding"] = {k: str(cfg[k]) for k in
                            ("n_top_genes", "n_pcs", "neighbor_pcs", "n_neighbors", "dm_components", "seed")}
    rna.write_h5ad(os.path.join(cfg["out"], "rna_embedded.h5ad"))

    tu.style()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    tu.scatter_embedding(axes[0], rna, None, categorical=True, cfg=cfg,
                         title="UMAP, annotated cell types")
    tu.panel_letter(axes[0], "a")
    # diffusion components 1-2: DC0 is the trivial constant component
    dm = rna.obsm["X_diffmap"]
    cols = tu.celltype_colors(cfg)
    for c in cfg["celltype_order"]:
        m = (rna.obs["celltype"].astype(str) == c).to_numpy()
        if m.any():
            axes[1].scatter(dm[m, 1], dm[m, 2], s=4, c=cols[c], linewidths=0, rasterized=True)
    axes[1].set_xlabel("DC1"), axes[1].set_ylabel("DC2")
    axes[1].set_xticks([]), axes[1].set_yticks([])
    axes[1].set_title("diffusion map")
    tu.panel_letter(axes[1], "b")
    axes[2].plot(np.arange(1, len(var_ratio) + 1), 100 * var_ratio, marker="o", ms=2.5,
                 color=tu.FOCAL, lw=0.8)
    axes[2].set_xlabel("principal component"), axes[2].set_ylabel("variance explained (%)")
    axes[2].margins(0.04)
    tu.panel_letter(axes[2], "c")
    tu.save_fig(fig, "embedding.png", cfg)


def _root(cfg: dict = CFG) -> None:
    """
    Choose the initial state: one root cell for Palantir, a root set for CellRank.

    Cells of ``cfg["root_celltype"]`` are scored on ``cfg["root_markers"]``.
    The root set is the ``cfg["root_set_size"]`` highest-scoring cells; the
    root cell is the highest-scoring cell, and is therefore part of the set.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Nothing. Writes ``root.json`` (root cell, root set, markers used, score
    summary) and the figure ``root.png``.
    """
    rna = tu.read_h5ad("rna_embedded.h5ad", cfg)
    ct = rna.obs["celltype"].astype(str)

    markers = [m for m in cfg["root_markers"] if m in rna.var_names]
    absent = sorted(set(cfg["root_markers"]) - set(markers))
    if absent:
        tu.log(f"  WARNING root markers absent from the data: {absent}")
    sc.tl.score_genes(rna, markers, score_name="root_score", random_state=SEED)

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

    payload = dict(root=root, root_set=root_set, root_celltype=cfg["root_celltype"],
                   root_markers=markers, root_set_size=cfg["root_set_size"],
                   score_root=float(score.iloc[0]),
                   score_set_min=float(score.iloc[cfg["root_set_size"] - 1]),
                   score_cluster_median=float(score.median()),
                   direction_source="progenitor marker biology")
    tu.write_json(payload, "root.json", cfg)

    tu.style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    ax = axes[0]
    tu.scatter_embedding(ax, rna, None, categorical=True, cfg=cfg, s=3)
    tu.mark_cells(ax, rna, root_set, marker="o", s=18)
    tu.mark_cells(ax, rna, [root], marker="*", s=120)
    tu.panel_letter(ax, "a")
    ax = axes[1]
    im = tu.scatter_embedding(ax, rna, rna.obs["root_score"].to_numpy(), cmap="magma",
                              title="progenitor marker score", cfg=cfg)
    fig.colorbar(im, ax=ax, fraction=0.046)
    tu.panel_letter(ax, "b")
    tu.save_fig(fig, "root.png", cfg)


STAGES = {"embed": _embed, "root": _root}


def run(stage: str = "all", cfg: dict = CFG) -> None:
    np.random.seed(tu.SEED)
    os.makedirs(cfg["out"], exist_ok=True)
    for name in (list(STAGES) if stage == "all" else [stage]):
        STAGES[name](cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=list(STAGES) + ["all"])
    parser.add_argument("--out", type=str, default=None,
                        help=f"output folder (default: {tu.OUT})")
    args = parser.parse_args()
    cfg = dict(CFG, out=args.out) if args.out is not None else CFG
    run(args.stage, cfg)
