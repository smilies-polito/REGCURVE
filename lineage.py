"""
S2 -- lineage domain.

For each lineage l, independently of any gene:
  1. select    C_l = {c : W[c,l] > 0, W[c,l] >= alpha * max_k W[c,k]}
  2. normalize w~ = W[:,l] / sum_{C_l} W[:,l] on C_l, 0 elsewhere
  3. tau -> u  weighted mid-point ECDF of tau under w~ (order-only, TI-clock invariant)
  4. metrics   n_cells, mass, n_eff, retained mass, support, adequacy verdict

Lineages are always all of uns["lineages"]; a lineage is skipped downstream only
when its adequacy verdict fails.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import anndata as ad
import numpy as np
import pandas as pd

import utils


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

    # ------------------------------------------------------------------ build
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

    # ------------------------------------------------------------------ store
    def uns_entry(self) -> dict:
        """h5-serialisable metrics + parameters."""
        m = dict(self.metrics)
        m["reasons"] = "; ".join(m["reasons"])
        m["support_tau"] = np.asarray(m["support_tau"], dtype=np.float64)
        m["adequate"] = bool(m["adequate"])
        return dict(metrics=m, params=dict(self.params))

    def write(self, mdata) -> None:
        """In-memory only: obs u_<l>, w_<l>; uns['lineage_domain'][l]."""
        mdata.obs[f"u_{self.lineage}"] = self.u
        mdata.obs[f"w_{self.lineage}"] = self.weights
        mdata.uns.setdefault("lineage_domain", {})[self.lineage] = self.uns_entry()

    @staticmethod
    def save(domains: dict, obs_names, path) -> None:
        """Write the S2 output of all lineages to an obs-only AnnData (the input MuData is never rewritten)."""
        obs = pd.DataFrame(index=pd.Index(obs_names, name="cell"))
        for name, d in domains.items():
            obs[f"u_{name}"] = d.u
            obs[f"w_{name}"] = d.weights
        a = ad.AnnData(obs=obs)
        a.uns["lineage_domain"] = {name: d.uns_entry() for name, d in domains.items()}
        a.write_h5ad(path, compression="gzip")

    def summary(self) -> dict:
        m = self.metrics
        return dict(lineage=self.lineage, n_cells=m["n_cells"], mass=m["mass"], n_eff=m["n_eff"],
                    retained_mass=m["retained_mass"],
                    n_distinct_tau=m["n_distinct_tau"], support_tau_lo=m["support_tau"][0],
                    support_tau_hi=m["support_tau"][1], adequate=m["adequate"],
                    reasons="; ".join(m["reasons"]))
