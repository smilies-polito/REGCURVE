from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

try:
    from . import ti_utils as tu
except ImportError:              # run as a script: python preprocessing/ti_palantir.py
    import ti_utils as tu

PALANTIR_DEFAULTS = dict(
    dm_components=10,
    knn=30,
    n_waypoints=500,
    # joblib's loky backend calls os.sysconf('SC_SEM_NSEMS_MAX'), which some
    # sandboxes block; set to 1 there.
    palantir_n_jobs=-1,
    seed=42,
)


def run(cfg: dict) -> None:
    """
    Run Palantir from the root cell of ``root.json`` and write its GRETA input.

    Terminal states are not imposed or selected: ``run_palantir`` is called
    with ``terminal_states=None`` and Palantir detects them itself. Each
    terminal state is then named by the annotated cell type of its cell.

    Parameters
    ----------
    cfg
        Configuration dictionary: ``out`` (folder holding
        ``rna_embedded.h5ad`` and ``root.json``, also the output folder),
        ``celltype_key`` and the keys of `PALANTIR_DEFAULTS`.

    Returns
    -------
    Nothing. Writes the S1 outputs ``pseudotime_palantir.csv``,
    ``membership_palantir.csv``, ``states_palantir.csv`` (initial state = the
    root cell; terminal states = the cells Palantir detected; Palantir has no
    intermediate states) and ``ti_palantir.json``, and the figures
    ``ti_palantir.png`` and ``ti_palantir_summary.png``. The MuData is built
    afterwards by ``build_mudata.py``.
    """
    import palantir

    seed = cfg["seed"]
    key = cfg["celltype_key"]
    rna = tu.read_h5ad("rna_embedded.h5ad", cfg)
    if key not in rna.obs:
        raise KeyError(f"rna.obs has no column {key!r}; available: {list(rna.obs.columns)}")
    root_info = tu.read_root(cfg)
    root = root_info["root"]
    ct = rna.obs[key].astype(str)

    # plotting / summary settings derived from the data, not from a dataset preset
    pcfg = dict(cfg, celltype_order=tu.celltype_order_from_data(rna, key),
                progenitor_celltypes=(root_info.get("root_celltype", ct.loc[root]),))

    palantir.utils.run_diffusion_maps(rna, n_components=cfg["dm_components"],
                                      pca_key="X_pca", seed=seed)
    palantir.utils.determine_multiscale_space(rna)

    palantir.core.run_palantir(rna, early_cell=root, terminal_states=None,
                               knn=cfg["knn"], num_waypoints=cfg["n_waypoints"],
                               n_jobs=cfg["palantir_n_jobs"],
                               use_early_cell_as_start=True, seed=seed)

    pseudotime = pd.Series(rna.obs["palantir_pseudotime"].to_numpy(), index=rna.obs_names)
    entropy = pd.Series(rna.obs["palantir_entropy"].to_numpy(), index=rna.obs_names)
    fp = rna.obsm["palantir_fate_probabilities"]
    if isinstance(fp, pd.DataFrame):
        membership = fp.copy()
    else:
        membership = pd.DataFrame(np.asarray(fp), index=rna.obs_names,
                                  columns=rna.uns["palantir_fate_probabilities_columns"])
    membership.index = rna.obs_names
    if membership.shape[1] == 0:
        raise RuntimeError("Palantir detected no terminal state from this root: no waypoint "
                           "passed its stationary-distribution cutoff, so there are no lineages")

    # columns are the terminal cells' barcodes; name each by its annotated cell type
    term_cells = [str(b) for b in membership.columns]
    labels = tu.label_states({b: [b] for b in term_cells}, ct)
    terminals = pd.Series({b: labels[b] for b in term_cells}, name="lineage")
    membership.columns = [labels[b] for b in term_cells]
    tu.log(f"Palantir detected {len(terminals)} terminal states: {terminals.to_dict()}")
    tu.log(f"pseudotime range {pseudotime.min():.3f}-{pseudotime.max():.3f}; "
           f"lineages {list(membership.columns)}")

    states = pd.DataFrame(
        [dict(barcode=root, kind="initial", state=ct.loc[root])]
        + [dict(barcode=b, kind="terminal", state=l) for b, l in terminals.items()])
    params = dict(
        tool="palantir",
        root=root,
        celltype_key=key,
        initial_selection="the root cell of root.json (ti_embed.py)",
        terminal_selection="detected by Palantir (run_palantir, terminal_states=None)",
        terminal_barcodes=list(terminals.index),
        terminal_labels=list(terminals.to_numpy()),
        settings={k: cfg[k] for k in PALANTIR_DEFAULTS},
    )
    tu.write_tool_outputs("palantir", pseudotime, membership, states, params, cfg)

    tu.style()
    tab = tu.fate_summary(rna, pseudotime, membership, "palantir", pcfg, celltype_key=key)
    tu.save_fig(tu.plot_ti(rna, pseudotime, membership, entropy, terminals, root, "Palantir", pcfg),
                "ti_palantir.png", cfg)
    tu.save_fig(tu.plot_fate_summary(rna, pseudotime, membership, tab, "Palantir", pcfg,
                                     celltype_key=key),
                "ti_palantir_summary.png", cfg)
    tu.log(f"done; peak RSS {tu.peak_rss_gb():.1f} GiB")


if __name__ == "__main__":
    d = PALANTIR_DEFAULTS
    parser = argparse.ArgumentParser(description="Palantir trajectory inference.")
    parser.add_argument("--out", type=str, required=True,
                        help="folder holding rna_embedded.h5ad and root.json (from "
                             "ti_embed.py); outputs are written there")
    parser.add_argument("--celltype-key", type=str, default="celltype",
                        help="obs column holding the cell-type labels (default: celltype)")
    parser.add_argument("--seed", type=int, default=d["seed"],
                        help=f"random seed (default: {d['seed']})")
    parser.add_argument("--dm-components", type=int, default=d["dm_components"],
                        help=f"diffusion components (default: {d['dm_components']})")
    parser.add_argument("--knn", type=int, default=d["knn"],
                        help=f"nearest neighbours for Palantir's graphs (default: {d['knn']})")
    parser.add_argument("--n-waypoints", type=int, default=d["n_waypoints"],
                        help=f"waypoints sampled (default: {d['n_waypoints']})")
    parser.add_argument("--n-jobs", type=int, default=d["palantir_n_jobs"],
                        help=f"parallel jobs; 1 where joblib's loky backend is blocked "
                             f"(default: {d['palantir_n_jobs']})")
    args = parser.parse_args()

    cfg = dict(out=args.out, celltype_key=args.celltype_key, seed=args.seed,
               dm_components=args.dm_components, knn=args.knn,
               n_waypoints=args.n_waypoints, palantir_n_jobs=args.n_jobs)
    np.random.seed(cfg["seed"])
    os.makedirs(cfg["out"], exist_ok=True)
    run(cfg)
