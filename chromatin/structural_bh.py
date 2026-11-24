"""
BH over all tests of one chromatin-contribution run (chromatin/structural.py).

The family is every permutation test of the run: datasets x tools x lineages x joint representations
(E+P, E+D, E+P+D) x statistics (homogeneity, completeness, silhouette). The step needs the
structure_<tool>.tsv of every expected dataset and tool and stops, naming them, if any is missing.

Output: <output>/chromatin_structure_bh/<run>/structure_bh.tsv, one row per test:
    dataset, tool, code, representation, statistic, observed, null_mean, p, direction, q

    python -m chromatin.structural_bh --output output --chain <domain>/<fit>/<label>/<portrait>/<distance>/<cluster> \\
        --run eused_kselect_perm1000_boot20x0.8_seed0
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from chromatin.structural import STAGE, TESTED

DATASETS = ("share_seq", "10x_genomics")
TOOLS = ("cellrank", "palantir")


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (monotone, capped at 1); NaN p-values stay NaN."""
    p = np.asarray(p, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def collect(output: str, chain: str, run: str, datasets=DATASETS, tools=TOOLS) -> pd.DataFrame:
    paths = {(d, t): os.path.join(output, d, STAGE, chain, run, f"structure_{t}.tsv")
             for d in datasets for t in tools}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("missing tables, no q-values written:\n  " + "\n  ".join(missing))
    tests = []
    for p in paths.values():
        t = pd.read_csv(p, sep="\t")
        t = t[t.representation != "E"]
        for s in TESTED:
            tests.append(pd.DataFrame(dict(dataset=t.dataset, tool=t.tool, code=t.code,
                                           representation=t.representation, statistic=s, observed=t[s],
                                           null_mean=t[f"null_mean_{s}"], p=t[f"p_{s}"],
                                           direction=t[f"dir_{s}"])))
    out = pd.concat(tests, ignore_index=True)
    out["q"] = bh(out.p.to_numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chain", required=True, help="run folders from domain to cluster run, joined by /")
    ap.add_argument("--run", required=True, help="chromatin_structure run name")
    a = ap.parse_args(argv)
    try:
        table = collect(a.output, a.chain, a.run)
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    out_dir = os.path.join(a.output, f"{STAGE}_bh", a.run)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "structure_bh.tsv")
    table.to_csv(path, sep="\t", index=False)
    print(f"{len(table)} tests, {int((table.q < 0.05).sum())} with q < 0.05; wrote {path}")


if __name__ == "__main__":
    main()
