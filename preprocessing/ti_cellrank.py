from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

try:
    from . import ti_utils as tu
except ImportError:              # run as a script: python preprocessing/ti_cellrank.py
    import ti_utils as tu

CELLRANK_DEFAULTS = dict(
    dpt_n_dcs=10,
    kernel_weights=(0.8, 0.2),      # (connectivity, pseudotime)
    n_schur=20,
    gpcca_method="krylov",
    n_states_range=(3, 10),
    initial_n_cells=30,             # CellRank's default for predict_initial_states
    cr_n_jobs=8,
    cr_backend="threading",
    cr_progress=False,
    use_petsc=False,
    seed=42,
)


def _root_dpt(rna, root: str, cfg: dict) -> pd.Series:
    """Diffusion pseudotime from the root cell (scanpy scales it to [0, 1])."""
    rna.uns["iroot"] = int(rna.obs_names.get_loc(root))
    sc.tl.dpt(rna, n_dcs=cfg["dpt_n_dcs"])
    dpt = rna.obs["dpt_pseudotime"].to_numpy(dtype=float).copy()
    bad = ~np.isfinite(dpt)
    if bad.any():   
        raise RuntimeError(f"{int(bad.sum())} cells have non-finite DPT from root {root}")
    tu.log(f"DPT from root {root}: range {dpt.min():.3f}-{dpt.max():.3f}")
    return pd.Series(dpt, index=rna.obs_names)


def _initial_state(g, root: str, celltype: pd.Series, cfg: dict) -> dict | None:
    """
    Let CellRank infer one initial macrostate (lowest coarse stationary mass).

    Reported only: the initial state does not enter the fate probabilities.
    Returns None, with a warning, when CellRank refuses it because its cells
    overlap a terminal state.
    """
    try:
        g.predict_initial_states(n_states=1, n_cells=cfg["initial_n_cells"])
    except ValueError as e:
        if "overlapping" not in str(e):
            raise
        tu.log(f"  WARNING CellRank's initial macrostate overlaps a terminal state; "
               f"no initial state reported ({e})")
        return None
    init = g.initial_states
    name = str(init.cat.categories[0])
    cells = init.index[init.astype(str) == name]
    comp = celltype.loc[cells].value_counts()
    info = dict(macrostate=name, n_cells=int(len(cells)), majority=str(comp.index[0]),
                majority_frac=float(comp.iloc[0] / comp.sum()),
                contains_root=bool(root in set(cells)))
    tu.log(f"initial macrostate {name}: {info['n_cells']} cells, majority {info['majority']} "
           f"({info['majority_frac']:.0%}); root cell {'in' if info['contains_root'] else 'NOT in'} it")
    return info


def _macrostates(g, cfg: dict) -> tuple[int, tuple[int, int]]:
    """Let GPCCA pick the number of macrostates, lowering the upper bound if it splits a conjugate pair."""
    lo, hi = cfg["n_states_range"]
    while hi > lo:
        try:
            g.compute_macrostates(n_states=[lo, hi], cluster_key=cfg["celltype_key"])
            break
        except ValueError as e:
            if "complex conjugate" not in str(e):
                raise
            tu.log(f"  n_states range [{lo}, {hi}] splits a complex-conjugate pair; trying [{lo}, {hi - 1}]")
            hi -= 1
    else:
        raise RuntimeError(f"no valid n_states range within {cfg['n_states_range']}")
    n = len(g.macrostates.cat.categories)
    tu.log(f"GPCCA chose {n} macrostates within [{lo}, {hi}]")
    if n == hi:
        tu.log(f"  WARNING chosen number equals the upper bound {hi}: no clear optimum in range")
    return n, (lo, hi)


def _macrostate_table(g, celltype: pd.Series, terminal_names,
                      initial_name: str | None = None) -> pd.DataFrame:
    ms = g.macrostates
    names = list(ms.cat.categories)
    stat = np.asarray(g.coarse_stationary_distribution).ravel()
    stab = np.diag(np.asarray(g.coarse_T))
    rows = []
    for i, s in enumerate(names):
        cells = ms.index[ms == s]
        comp = celltype.loc[cells].value_counts()
        rows.append(dict(macrostate=str(s), n_cells=int(len(cells)), majority=str(comp.index[0]),
                         majority_frac=float(comp.iloc[0] / comp.sum()),
                         stationary=float(stat[i]), stability=float(stab[i]),
                         terminal=str(s) in set(map(str, terminal_names)),
                         initial=str(s) == initial_name))
    return pd.DataFrame(rows).sort_values("stationary", ascending=False).reset_index(drop=True)


def _plot_macrostates(rna, g, table: pd.DataFrame, cfg: dict):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    ax = axes[0]
    xy = rna.obsm["X_umap"]
    ms = g.macrostates.astype(str)
    ax.scatter(xy[:, 0], xy[:, 1], s=3, c=tu.GREY, linewidths=0, alpha=0.5, rasterized=True)
    pal = dict(zip(table["macrostate"], tu.OKABE_ITO * 2))
    flags = table.set_index("macrostate")
    for s in table["macrostate"]:
        m = (ms == s).to_numpy()
        tag = " (terminal)" if flags.loc[s, "terminal"] else ""
        tag += " (initial)" if flags.loc[s, "initial"] else ""
        ax.scatter(xy[m, 0], xy[m, 1], s=14, c=pal[s], linewidths=0.3, edgecolors="black",
                   label=f"{s}{tag}")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"{len(table)} macrostates chosen by GPCCA")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.2)
    tu.panel_letter(ax, "a")
    ax = axes[1]
    x = np.arange(len(table))
    colors = [tu.ACCENT if t else (tu.GREY if i else tu.FOCAL)
              for t, i in zip(table["terminal"], table["initial"])]
    ax.bar(x, table["stationary"], color=colors)
    ax.set_xticks(x, table["macrostate"], rotation=55, ha="right")
    ax.set_ylabel("coarse stationary mass")
    ax.set_title("terminal (orange) by CellRank; initial (grey) = lowest")
    tu.panel_letter(ax, "b")
    return fig


def run(cfg: dict) -> None:
    """
    Run CellRank with self-chosen macrostates and terminal states, and write its GRETA input.

    Parameters
    ----------
    cfg
        Configuration dictionary.

    Returns
    -------
    Nothing. Writes the S1 outputs ``pseudotime_cellrank.csv``,
    ``membership_cellrank.csv``, ``states_cellrank.csv`` (cells of the
    initial, intermediate and terminal macrostates) and
    ``ti_cellrank.json`` (parameters, provenance, macrostate table), and the
    figures ``ti_cellrank.png``, ``ti_cellrank_summary.png`` and
    ``macrostates_cellrank.png``. The MuData is built afterwards by
    ``build_mudata.py``.
    """
    import cellrank as cr

    key = cfg["celltype_key"]
    rna = tu.read_h5ad("rna_embedded.h5ad", cfg)
    if key not in rna.obs:
        raise KeyError(f"rna.obs has no column {key!r}; available: {list(rna.obs.columns)}")
    root_info = tu.read_root(cfg)
    root = root_info["root"]  
    ct = rna.obs[key].astype(str)

    pcfg = dict(cfg, celltype_order=tu.celltype_order_from_data(rna, key),
                progenitor_celltypes=(root_info.get("root_celltype", ct.loc[root]),))

    pseudotime = _root_dpt(rna, root, cfg)
    rna.obs["cr_pseudotime"] = pseudotime.to_numpy()

    wc, wp = cfg["kernel_weights"]
    ck = cr.kernels.ConnectivityKernel(rna).compute_transition_matrix()
    pk = cr.kernels.PseudotimeKernel(rna, time_key="cr_pseudotime").compute_transition_matrix(
        n_jobs=cfg["cr_n_jobs"], backend=cfg["cr_backend"], show_progress_bar=cfg["cr_progress"])
    kernel = wc * ck + wp * pk

    g = cr.estimators.GPCCA(kernel)
    g.compute_schur(n_components=cfg["n_schur"], method=cfg["gpcca_method"])
    n_states, used_range = _macrostates(g, cfg)

    g.predict_terminal_states()
    term = g.terminal_states
    if term is None or len(term.cat.categories) == 0:
        raise RuntimeError("CellRank found no terminal state: no macrostate passed its "
                           "stability threshold")
    term_names = [str(s) for s in term.cat.categories]
    initial = _initial_state(g, root, ct, cfg)
    table = _macrostate_table(g, ct, term_names,
                              initial["macrostate"] if initial is not None else None)
    tu.log("macrostates (by stationary mass):\n" + table.round(3).to_string(index=False))

    groups = {s: list(term.index[term.astype(str) == s]) for s in term_names}
    labels = tu.label_states(groups, ct)
    terminals = pd.Series({b: labels[s] for s, cells in groups.items() for b in cells},
                          name="lineage")
    sizes = {labels[s]: len(c) for s, c in groups.items()}
    tu.log(f"CellRank found {len(term_names)} terminal states: {labels}; "
           f"cells per state {sizes}")

    g.compute_fate_probabilities(use_petsc=cfg["use_petsc"], n_jobs=cfg["cr_n_jobs"],
                                 backend=cfg["cr_backend"], show_progress_bar=cfg["cr_progress"])
    fp = g.fate_probabilities
    membership = pd.DataFrame(np.asarray(fp.X), index=rna.obs_names,
                              columns=[labels[str(n)] for n in fp.names])
    ent = -(membership.clip(lower=1e-12) * np.log(membership.clip(lower=1e-12))).sum(axis=1)
    tu.log(f"lineages {list(membership.columns)}")

    # states: terminal macrostates (CellRank's rule), the initial macrostate if
    # CellRank could set one, and every other macrostate as intermediate
    rows = [dict(barcode=b, kind="terminal", state=l) for b, l in terminals.items()]
    init_name = initial["macrostate"] if initial is not None else None
    init_label = None
    if init_name is not None:
        init = g.initial_states
        cells = [str(b) for b in init.index[init.astype(str) == init_name]]
        init_label = tu.label_states({init_name: cells}, ct)[init_name]
        rows += [dict(barcode=b, kind="initial", state=init_label) for b in cells]
    ms = g.macrostates.astype(str)
    inter = {n: [str(b) for b in ms.index[ms == n]]
             for n in table["macrostate"] if n not in set(term_names) and n != init_name}
    inter_labels = tu.label_states(inter, ct) if inter else {}
    rows += [dict(barcode=b, kind="intermediate", state=inter_labels[n])
             for n, cells in inter.items() for b in cells]
    states = pd.DataFrame(rows)
    tu.log(f"intermediate macrostates: {inter_labels or 'none'}")

    params = dict(
        tool="cellrank",
        root=root,
        celltype_key=key,
        clock=f"scanpy DPT from the root cell ({cfg['dpt_n_dcs']} diffusion components)",
        kernel=f"{wc} * ConnectivityKernel + {wp} * PseudotimeKernel(root DPT)",
        n_states_selection=("GPCCA minChi criterion within n_states_range; upper bound "
                            "lowered while it splits a complex-conjugate eigenvalue pair"),
        n_states_range=[int(x) for x in used_range],
        n_states_chosen=int(n_states),
        terminal_selection=("CellRank predict_terminal_states defaults: macrostates with "
                            "coarse self-transition probability >= 0.96"),
        terminal_macrostates=term_names,
        terminal_labels=[labels[n] for n in term_names],
        initial_selection=("CellRank predict_initial_states: macrostate with the lowest "
                           f"coarse stationary mass, top {cfg['initial_n_cells']} cells"),
        initial_macrostate=init_name,
        initial_label=init_label,
        initial_contains_root=(initial["contains_root"] if initial is not None else None),
        intermediate_macrostates=list(inter),
        intermediate_labels=[inter_labels[n] for n in inter],
        macrostates=table.to_dict(orient="records"),
        settings={k: (list(v) if isinstance(v, tuple) else v)
                  for k, v in cfg.items() if k in CELLRANK_DEFAULTS},
    )
    tu.write_tool_outputs("cellrank", pseudotime, membership, states, params, cfg)

    tu.style()
    tab = tu.fate_summary(rna, pseudotime, membership, "cellrank", pcfg, celltype_key=key)
    tu.save_fig(tu.plot_ti(rna, pseudotime, membership, ent, terminals, root,
                           "CellRank 2", pcfg), "ti_cellrank.png", cfg)
    tu.save_fig(tu.plot_fate_summary(rna, pseudotime, membership, tab, "CellRank 2", pcfg,
                                     celltype_key=key),
                "ti_cellrank_summary.png", cfg)
    tu.save_fig(_plot_macrostates(rna, g, table, cfg), "macrostates_cellrank.png", cfg)

    tu.log(f"done; peak RSS {tu.peak_rss_gb():.1f} GiB")


if __name__ == "__main__":
    d = CELLRANK_DEFAULTS
    parser = argparse.ArgumentParser(description="CellRank 2 trajectory inference.")
    parser.add_argument("--out", type=str, required=True,
                        help="folder holding rna_embedded.h5ad and root.json (from "
                             "ti_embed.py); outputs are written there")
    parser.add_argument("--celltype-key", type=str, default="celltype",
                        help="obs column holding the cell-type labels (default: celltype)")
    parser.add_argument("--seed", type=int, default=d["seed"],
                        help=f"random seed (default: {d['seed']})")
    parser.add_argument("--dpt-n-dcs", type=int, default=d["dpt_n_dcs"],
                        help=f"diffusion components used by DPT (default: {d['dpt_n_dcs']})")
    parser.add_argument("--kernel-weights", type=float, nargs=2, default=d["kernel_weights"],
                        metavar=("W_CONNECTIVITY", "W_PSEUDOTIME"),
                        help=f"weights of the connectivity and pseudotime kernels "
                             f"(default: {d['kernel_weights'][0]} {d['kernel_weights'][1]})")
    parser.add_argument("--n-schur", type=int, default=d["n_schur"],
                        help=f"Schur vectors computed (default: {d['n_schur']})")
    parser.add_argument("--gpcca-method", type=str, default=d["gpcca_method"],
                        choices=("krylov", "brandts"),
                        help=f"Schur decomposition method (default: {d['gpcca_method']})")
    parser.add_argument("--n-states-range", type=int, nargs=2, default=d["n_states_range"],
                        metavar=("MIN", "MAX"),
                        help=f"range in which GPCCA chooses the number of macrostates "
                             f"(default: {d['n_states_range'][0]} {d['n_states_range'][1]})")
    parser.add_argument("--initial-n-cells", type=int, default=d["initial_n_cells"],
                        help=f"cells assigned to the inferred initial macrostate "
                             f"(default: {d['initial_n_cells']})")
    parser.add_argument("--n-jobs", type=int, default=d["cr_n_jobs"],
                        help=f"parallel jobs (default: {d['cr_n_jobs']})")
    parser.add_argument("--backend", type=str, default=d["cr_backend"],
                        help=f"joblib backend (default: {d['cr_backend']})")
    parser.add_argument("--progress", action="store_true",
                        help="show CellRank progress bars")
    parser.add_argument("--use-petsc", action="store_true",
                        help="solve fate probabilities with PETSc")
    args = parser.parse_args()

    lo, hi = args.n_states_range
    if not 2 <= lo < hi:
        parser.error(f"--n-states-range needs 2 <= MIN < MAX, got {lo} {hi}")

    cfg = dict(out=args.out, celltype_key=args.celltype_key, seed=args.seed,
               dpt_n_dcs=args.dpt_n_dcs, kernel_weights=tuple(args.kernel_weights),
               n_schur=args.n_schur, gpcca_method=args.gpcca_method,
               n_states_range=(lo, hi), initial_n_cells=args.initial_n_cells,
               cr_n_jobs=args.n_jobs, cr_backend=args.backend,
               cr_progress=args.progress, use_petsc=args.use_petsc)
    np.random.seed(cfg["seed"])
    os.makedirs(cfg["out"], exist_ok=True)
    run(cfg)
