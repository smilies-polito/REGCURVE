from __future__ import annotations

import argparse
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse

try:
    from . import ti_utils as tu
except ImportError:
    import ti_utils as tu

TOOLS = ("palantir", "cellrank")
EMBEDDINGS = ("X_umap", "X_pca", "X_diffmap")


def _read(out: str, name: str, hint: str) -> ad.AnnData:
    path = os.path.join(out, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing --- {hint}")
    return ad.read_h5ad(path)


def _for_uns(x):
    """Make a JSON-like value writable to ``.uns``: drop None, tables of records become DataFrames."""
    if isinstance(x, dict):
        return {str(k): _for_uns(v) for k, v in x.items() if v is not None}
    if isinstance(x, (list, tuple)):
        if x and all(isinstance(v, dict) for v in x):
            return pd.DataFrame(list(x))
        return [_for_uns(v) for v in x if v is not None]
    return x


def build(out: str, tool: str, celltype_key: str = "celltype") -> str:
    """
    Assemble ``greta_input_<tool>.h5mu`` in ``out``.

    Modalities ``R`` (log-normalised expression, ``rna.h5ad``), ``P`` and ``D``
    (promoter / distal activity layers of ``gagam_PDA.h5ad``) on the genes
    shared by expression and GAGAM, and the cells present in every input. The
    GAGAM ``.X`` is not read: it holds ``log1p(P) + log1p(D)``, not a total
    activity.

    Returns
    -------
    Path of the written MuData, which contains

    ``.mod['R'].var['highly_variable']``
        Highly variable genes used by ``ti_embed.py`` (False for genes outside them).
    ``.obs['pseudotime']``, ``.obs['celltype']``
        The tool's pseudotime; the annotation from ``obs[celltype_key]``.
    ``.obs['initial_state']``, ``.obs['intermediate_state']``, ``.obs['terminal_state']``
        Categorical: the state label of the cells in a state of that kind,
        missing elsewhere.
    ``.obsm['membership']``
        Cells x lineages fate probabilities W (columns = terminal states).
    ``.obsm['X_umap']``, ``.obsm['X_pca']``, ``.obsm['X_diffmap']``
        Embedding from ``ti_embed.py``.
    ``.uns['lineages']``, ``.uns['terminal_states']``
        Lineage names; their colours.
    ``.uns['states']``
        Number of cells per state, by kind.
    ``.uns['greta_ti']``
        The tool's parameters and provenance (``ti_<tool>.json``, also kept
        verbatim under ``params_json``).
    ``.uns['embedding']``, ``.uns['root']``
        ``ti_embed.py`` settings and ``root.json``.
    ``.uns['greta_gagam']``, ``.uns['greta_transform']``
        GAGAM settings and transform.
    """
    import mudata as md

    rna = _read(out, "rna.h5ad", "run the preprocessing first")
    gag = _read(out, "gagam_PDA.h5ad", "run the preprocessing (gagam stage) first")
    emb = _read(out, "rna_embedded.h5ad", "run ti_embed.py --stage embed first")
    root_info = tu.read_root(dict(out=out))
    ptime, W, states, params = tu.read_tool_outputs(tool, out)
    if celltype_key not in rna.obs:
        raise KeyError(f"rna.obs has no column {celltype_key!r}; available: {list(rna.obs.columns)}")
    for k in ("P", "D"):
        if k not in gag.layers:
            raise KeyError(f"gagam_PDA.h5ad has no layer {k!r}")

    genes = pd.Index(sorted(set(rna.var_names.astype(str)) & set(gag.var_names.astype(str))))
    tu.log(f"genes: RNA {rna.n_vars}, GAGAM {gag.n_vars}, shared {len(genes)}")
    if len(genes) == 0:
        raise ValueError("expression and GAGAM share no gene names")

    cells = rna.obs_names.astype(str)
    for name, idx in (("GAGAM", gag.obs_names), ("embedding", emb.obs_names),
                      ("pseudotime", ptime.index), ("membership", W.index)):
        missing = ~cells.isin(pd.Index(idx).astype(str))
        if missing.any():
            tu.log(f"  {name}: dropping {int(missing.sum())} cells absent there")
        cells = cells[~missing]

    r = rna[cells, genes]
    g = gag[cells, genes]
    e_var = r.var.copy()
    if "highly_variable" in emb.var:
        hv = emb.var["highly_variable"].astype(bool)
        hv.index = hv.index.astype(str)
        e_var["highly_variable"] = hv.reindex(genes, fill_value=False).to_numpy()
    mods = {"R": ad.AnnData(X=(r.X.tocsr() if issparse(r.X) else csr_matrix(r.X)),
                            obs=r.obs.copy(), var=e_var)}
    for k in ("P", "D"):
        mods[k] = ad.AnnData(X=csr_matrix(g.layers[k]), obs=g.obs.copy(), var=g.var.copy())

    mdata = md.MuData(mods)
    names = mdata.obs_names
    lineages = [str(c) for c in W.columns]
    mdata.obs["pseudotime"] = ptime.loc[names].to_numpy(dtype=np.float64)
    mdata.obs["celltype"] = r.obs[celltype_key].loc[names].astype(str).to_numpy()

    kept = states[states["barcode"].isin(set(names))]
    lost = len(states) - len(kept)
    if lost:
        tu.log(f"  states: {lost} state cells dropped with their cells")
    for kind in tu.STATE_KINDS:
        sub = kept[kept["kind"] == kind].set_index("barcode")["state"]
        cats = (lineages if kind == "terminal"
                else sorted(states.loc[states["kind"] == kind, "state"].unique()))
        mdata.obs[f"{kind}_state"] = pd.Categorical(sub.reindex(names).to_numpy(), categories=cats)
    unobserved = [l for l in lineages if not (mdata.obs["terminal_state"] == l).any()]
    if unobserved:
        raise ValueError(f"{tool}: lineages with no terminal cell among assembled cells: {unobserved}")

    mdata.obsm["membership"] = W.loc[names].astype(np.float64)
    for key in EMBEDDINGS:
        if key in emb.obsm:
            mdata.obsm[key] = np.asarray(emb[names].obsm[key], dtype=np.float64)

    order = tu.celltype_order_from_data(rna, celltype_key)
    mdata.uns["lineages"] = lineages
    mdata.uns["terminal_states"] = tu.lineage_colors(lineages, dict(celltype_order=order))
    mdata.uns["states"] = {kind: {str(k): int(v) for k, v in
                                  kept.loc[kept["kind"] == kind, "state"].value_counts().items()}
                           for kind in tu.STATE_KINDS}
    mdata.uns["greta_ti"] = {**_for_uns(params), "tool": tool,
                             "params_json": json.dumps(params)}
    mdata.uns["embedding"] = dict(emb.uns.get("embedding", {}))
    mdata.uns["root"] = _for_uns(root_info)
    mdata.uns["greta_gagam"] = dict(gag.uns.get("greta_gagam", {}))
    mdata.uns["greta_transform"] = str(gag.uns.get("greta_transform",
                                                   "P, D = log1p(raw / size_factor)"))

    path = os.path.join(out, f"greta_input_{tool}.h5mu")
    mdata.write(path)
    tu.log(f"wrote {path}")
    for k, v in mdata.mod.items():
        tu.log(f"  mod[{k}] {v.shape}")
    tu.log(f"  lineages {lineages}")
    for kind, n in mdata.uns["states"].items():
        tu.log(f"  {kind} states: {n or 'none'}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the GRETA input MuData of one TI tool.")
    parser.add_argument("--out", type=str, required=True,
                        help="dataset folder holding the preprocessing, ti_embed and trajectory-inference outputs; "
                             "the MuData is written there")
    parser.add_argument("--tool", type=str, required=True, choices=TOOLS,
                        help="trajectory-inference tool whose outputs are assembled")
    parser.add_argument("--celltype-key", type=str, default="celltype",
                        help="obs column of rna.h5ad holding the cell-type labels "
                             "(default: celltype)")
    args = parser.parse_args()
    build(args.out, args.tool, args.celltype_key)
