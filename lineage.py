from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd

import runs
import utils

OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
TOOLS = ("palantir", "cellrank")
TABLE = "domain.tsv"                     # one per domain run folder
DEFAULT_PARAMS = dict(alpha=0.1, n_basis=10, beta=10.0, q_lo=0.01, q_hi=0.99)
TABLE_COLUMNS = ["code", "dataset", "tool", "lineage", "n_cells", "n_eff", "mass",
                 "n_distinct_tau", "retained_mass", "support_tau_lo", "support_tau_hi",
                 "adequate", "reasons", "alpha", "n_basis", "beta", "q_lo", "q_hi",
                 "timestamp"]
REASON_SEP = "; "


def experiment_code(dataset: str, tool: str, lineage: str) -> str:
    """`<dataset>-<tool>-<lineage field>`; the lineage field keeps only [A-Za-z0-9_.], the rest
    (`-` included) becomes `_`, so `code.split("-", 2)` returns the three fields."""
    return f"{dataset}-{tool}-{re.sub(r'[^A-Za-z0-9_.]', '_', str(lineage))}"


def experiment_codes(dataset: str, tool: str, lineages) -> dict[str, str]:
    """lineage -> code for one run; raises if two lineages map to the same code."""
    codes, seen = {}, {}
    for name in lineages:
        code = experiment_code(dataset, tool, name)
        if code in seen:
            raise ValueError(f"lineages {seen[code]!r} and {name!r} both map to code {code!r}")
        seen[code] = name
        codes[name] = code
    return codes


def _scalar(v):
    """numpy scalar / 0-d array read from h5ad -> plain Python value."""
    v = v.item() if isinstance(v, np.generic) or (isinstance(v, np.ndarray) and v.ndim == 0) else v
    return v.decode() if isinstance(v, bytes) else v


@dataclass
class LineageDomain:
    lineage: str
    cells: np.ndarray            # bool (n_cells,), C_l
    weights: np.ndarray          # w~, sums to 1, 0 outside C_l
    u: np.ndarray                # (n_cells,) lineage coordinate; meaningful on C_l
    metrics: dict
    params: dict = field(default_factory=dict)

    @property
    def adequate(self) -> bool:
        return bool(self.metrics["adequate"])

    @property
    def rows(self) -> np.ndarray:
        """Integer indices of the cells of C_l."""
        return np.flatnonzero(self.cells)

    @classmethod
    def from_arrays(cls, tau, W, names, lineage, alpha=0.1, n_basis=10, beta=10.0,
                    q_lo=0.01, q_hi=0.99) -> "LineageDomain":
        tau = np.asarray(tau, dtype=np.float64)
        W = np.asarray(W, dtype=np.float64)
        j = names.index(lineage)
        cells = utils.lineage_cells(W, j, alpha=alpha)
        params = dict(alpha=alpha, n_basis=n_basis, beta=beta, q_lo=q_lo, q_hi=q_hi)
        if not cells.any():
            metrics = dict(n_cells=0, mass=0.0, n_eff=0.0,
                           retained_mass=0.0, n_distinct_tau=0, support_tau=[np.nan, np.nan],
                           adequate=False, reasons=["no cell passes the selection"])
            zeros = np.zeros_like(tau)
            return cls(lineage, cells, zeros, zeros, metrics, params)
        weights = utils.normalize_weights(W[:, j], cells)
        u = np.zeros_like(tau)
        u[cells] = utils.weighted_ecdf(tau[cells], weights[cells])
        metrics = utils.lineage_metrics(tau, W, j, cells, u, n_basis=n_basis, beta=beta,
                                        q_lo=q_lo, q_hi=q_hi)
        return cls(lineage, cells, weights, u, metrics, params)

    @classmethod
    def from_mudata(cls, mdata, lineage, tau=None, pseudotime_key="pseudotime",
                    membership_key="membership", **kw) -> "LineageDomain":
        """Function that constructs the LineageDomain from the MuData object.
        Params:
        mdata: MuData object
        lineage: str identifying the lineage
        tau: ordering if provided
        pseudotime_key: key in .obs used to retrieve ordring when tau is not used
        membership_key: key in .obsm where the membership matrix is stored. If the matrix has the ".columns" 
        attribute then lineage names are inferred from the matrix itself, otherwise they are supposed
        to be listed in .uns["lineages"]. 

        Results: Fitted LineageDomain for the lineage of interest.

        Note:
        `tau` overrides obs[pseudotime_key] (used by the invariance test; no MuData copy)."""
        W, names = utils.membership_matrix(mdata, membership_key)
        if tau is None:
            tau = mdata.obs[pseudotime_key].to_numpy(dtype=np.float64)
        return cls.from_arrays(tau, W, names, lineage, **kw)

    @classmethod
    def all(cls, mdata, tau=None, pseudotime_key="pseudotime", 
            membership_key = "membership", verbose=True, **kw) -> dict[str, "LineageDomain"]:
        """S2 for every lineage of uns['lineages']; inadequate lineages are warned about, not dropped.
        Params:
        mdata: MuData object storins modalities and results from TI
        tau: ordering if provided
        pseudotime_key: key in .obs used to retrieve ordring when tau is not used
        membership_key: key in .obsm where the membership matrix is stored. If the matrix has the ".columns" 
        attribute then lineage names are inferred from the matrix itself, otherwise they are supposed
        to be listed in .uns["lineages"]. 
        verbose: whether to print lineage adequacy values. 

        Result: Dictionary containing fitted LineageDomain for all lineages. 

        Warns the user if a lineage does not pass adequacy metrics. 
        """
        _, names = utils.membership_matrix(mdata, membership_key)
        out = {}
        for name in names:
            dom = cls.from_mudata(mdata, name, tau=tau, pseudotime_key = pseudotime_key, membership_key = membership_key, **kw)
            out[name] = dom
            m = dom.metrics
            if verbose:
                print(f"[S2] {name}: cells {m['n_cells']}, n_eff {m['n_eff']:.0f}, "
                      f"retained {m['retained_mass']:.3f}"
                      + ("" if dom.adequate else f"  INADEQUATE: {'; '.join(m['reasons'])}"))
            if not dom.adequate:
                warnings.warn(f"lineage {name!r} is inadequate and will be skipped: "
                              f"{'; '.join(m['reasons'])}")
        return out

    def uns_entry(self) -> dict:
        """h5-serialisable metrics + parameters."""
        m = dict(self.metrics)
        m["reasons"] = REASON_SEP.join(m["reasons"])
        m["support_tau"] = np.asarray(m["support_tau"], dtype=np.float64)
        m["adequate"] = bool(m["adequate"])
        return dict(metrics=m, params=dict(self.params))

    def write(self, path, obs_names, code, dataset, tool, timestamp) -> None:
        """Write this lineage alone to an obs-only AnnData: obs u, w (all cells); uns['lineage_domain']."""
        obs = pd.DataFrame({"u": self.u, "w": self.weights},
                           index=pd.Index([str(c) for c in obs_names], name="cell"))
        a = ad.AnnData(obs=obs)
        a.uns["lineage_domain"] = dict(code=code, dataset=dataset, tool=tool,
                                       lineage=self.lineage, timestamp=timestamp,
                                       **self.uns_entry())
        a.write_h5ad(path, compression="gzip")

    @classmethod
    def load(cls, path) -> tuple["LineageDomain", dict]:
        """Read a file written by `write`. Returns the domain and its identifiers
        (code, dataset, tool, lineage, timestamp) plus the cell names (`obs_names`)."""
        a = ad.read_h5ad(path)
        e = a.uns["lineage_domain"]
        m = {k: _scalar(v) for k, v in e["metrics"].items()}
        m["support_tau"] = [float(x) for x in np.asarray(e["metrics"]["support_tau"])]
        m["adequate"] = bool(m["adequate"])
        m["reasons"] = [r for r in str(m["reasons"]).split(REASON_SEP) if r]
        params = {k: _scalar(v) for k, v in e["params"].items()}
        weights = a.obs["w"].to_numpy(dtype=np.float64)
        u = a.obs["u"].to_numpy(dtype=np.float64)
        dom = cls(str(e["lineage"]), weights > 0, weights, u, m, params)
        ids = {k: str(e[k]) for k in ("code", "dataset", "tool", "lineage", "timestamp")}
        ids["obs_names"] = a.obs_names.copy()
        return dom, ids

    def summary(self) -> dict:
        m = self.metrics
        return dict(lineage=self.lineage, n_cells=m["n_cells"], mass=m["mass"], n_eff=m["n_eff"],
                    retained_mass=m["retained_mass"],
                    n_distinct_tau=m["n_distinct_tau"], support_tau_lo=m["support_tau"][0],
                    support_tau_hi=m["support_tau"][1], adequate=m["adequate"],
                    reasons="; ".join(m["reasons"]))


def table_rows(domains: dict, codes: dict, dataset: str, tool: str, timestamp: str) -> pd.DataFrame:
    """One row per lineage, in TABLE_COLUMNS order."""
    rows = []
    for name, d in domains.items():
        s = d.summary()
        rows.append(dict(code=codes[name], dataset=dataset, tool=tool, lineage=name,
                         **{k: s[k] for k in ("n_cells", "n_eff", "mass", "n_distinct_tau",
                                              "retained_mass", "support_tau_lo",
                                              "support_tau_hi", "adequate", "reasons")},
                         **{k: d.params[k] for k in ("alpha", "n_basis", "beta", "q_lo", "q_hi")},
                         timestamp=timestamp))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def update_table(path, rows: pd.DataFrame, dataset: str, tool: str,
                 columns: list = TABLE_COLUMNS) -> pd.DataFrame:
    """Drop the rows of (dataset, tool), add `rows`, rewrite the whole file with one header line.

    Existing rows are read as text and written back unchanged. The file is never appended to,
    so the header can only appear on the first line. Written to a temporary file then renamed.
    `columns` is the leading column order (S2's TABLE_COLUMNS by default; S3 passes its own).
    """
    if os.path.exists(path):
        old = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        old = old[~((old["dataset"] == dataset) & (old["tool"] == tool))]
        table = pd.concat([old, rows.astype(object)], ignore_index=True)
        extra = [c for c in table.columns if c not in columns]
        table = table[list(columns) + extra]
    else:
        table = rows
    tmp = f"{path}.tmp"
    table.to_csv(tmp, sep="\t", index=False, na_rep="")
    os.replace(tmp, path)
    return table


def run(dataset: str, tool: str, output: str = OUTPUT, **params) -> dict:
    """S2 for every lineage of output/<dataset>/greta_input_<tool>.h5mu (read only).

    Writes output/<dataset>/lineage_domain/<domain run>/<code>.h5ad per lineage, config.json and
    the run's domain.tsv; the domain run is named after the parameters (runs.domain_run_name).
    Returns {code: path of the lineage file}.
    """
    import mudata as md

    if tool not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, got {tool!r}")
    params = {**DEFAULT_PARAMS, **params}
    src = os.path.join(output, dataset, f"greta_input_{tool}.h5mu")
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} is missing --- run preprocessing/build_mudata.py "
                                f"--out {os.path.join(output, dataset)} --tool {tool} first")
    mdata = md.read_h5mu(src)
    _, names = utils.membership_matrix(mdata)
    codes = experiment_codes(dataset, tool, names)          # before computing or writing anything
    domains = LineageDomain.all(mdata, **params)
    timestamp = datetime.now().isoformat(timespec="seconds")

    run_name = runs.domain_run_name(params)
    out_dir = runs.domain_dir(output, dataset, run_name)
    runs.write_config(out_dir, stage="lineage_domain", run=run_name, dataset=dataset,
                      config=params)
    written = {}
    for name, d in domains.items():
        path = os.path.join(out_dir, f"{codes[name]}.h5ad")
        d.write(path, mdata.obs_names, codes[name], dataset, tool, timestamp)
        written[codes[name]] = path
        print(f"[S2] wrote {path}")
    table = os.path.join(out_dir, TABLE)
    update_table(table, table_rows(domains, codes, dataset, tool, timestamp), dataset, tool)
    print(f"[S2] updated {table} ({len(domains)} rows for {dataset}/{tool})")
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="dataset folder under output/ (e.g. share_seq, 10x_genomics)")
    parser.add_argument("--tool", type=str, required=True, choices=TOOLS,
                        help="trajectory-inference tool whose MuData is read")
    parser.add_argument("--alpha", type=float, default=DEFAULT_PARAMS["alpha"],
                        help="cell selection threshold; 0 disables selection (default: 0.1)")
    parser.add_argument("--n-basis", type=int, default=DEFAULT_PARAMS["n_basis"],
                        help="spline basis size K used by the adequacy test (default: 10)")
    parser.add_argument("--beta", type=float, default=DEFAULT_PARAMS["beta"],
                        help="adequacy factor: requires n_eff >= beta * K (default: 10)")
    parser.add_argument("--q-lo", type=float, default=DEFAULT_PARAMS["q_lo"],
                        help="lower u quantile of the reported tau support (default: 0.01)")
    parser.add_argument("--q-hi", type=float, default=DEFAULT_PARAMS["q_hi"],
                        help="upper u quantile of the reported tau support (default: 0.99)")
    parser.add_argument("--output", type=str, default=OUTPUT,
                        help=f"output root holding the dataset folders (default: {OUTPUT})")
    args = parser.parse_args()
    try:
        run(args.dataset, args.tool, output=args.output, alpha=args.alpha, n_basis=args.n_basis,
            beta=args.beta, q_lo=args.q_lo, q_hi=args.q_hi)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
