"""
Synthetic checks of chromatin/structural.py and chromatin/structural_bh.py (run on the server):

    a  planted refinement: D splits one E group in two           -> homogeneity ~ 1, completeness < 1
    b  planted reorganisation: D groups cut across the E groups  -> homogeneity and completeness < 0.6
    c  chromatin independent of E: the own-vs-swapped null       -> p_homogeneity and p_completeness > 0.01
    d  p formula: observed beyond all B null values              -> p = 1 / (1 + B)
    e  BH: known q-values

    python -m chromatin.check_structural
"""
from __future__ import annotations

import sys

import numpy as np

import clustering as cl
from chromatin.structural import StructureConfig, analyse_set, compare, two_sided
from chromatin.structural_bh import bh

P = 50
u = np.linspace(0, 1, P)
SHAPES = [np.sin(np.pi * u), u, -u, np.cos(np.pi * u)]
CCFG = cl.ClusteringConfig(method="kmedoids", k_min=2, k_max=8, kmedoids_n_init=3, min_cluster_size=5, seed=0)


def portraits(e_group, d_group, rng, noise=0.05):
    """(G, P, 3) centred curves: E from its group shape, P flat zero, D from its group shape."""
    G = len(e_group)
    Z = np.zeros((G, P, 3))
    Z[:, :, 0] = np.array([SHAPES[g] for g in e_group]) + noise * rng.standard_normal((G, P))
    Z[:, :, 2] = np.array([SHAPES[g] for g in d_group]) + noise * rng.standard_normal((G, P))
    return Z - Z.mean(axis=1, keepdims=True) * (np.abs(Z).sum(axis=1, keepdims=True) > 0)


def row(rows, name):
    return next(r for r in rows if r["representation"] == name)


def main() -> int:
    rng = np.random.default_rng(0)
    cfg = StructureConfig(n_perm=200, n_boot=3)
    fails = []

    # a: E has 2 groups (sin, u); D splits E group 0 into two distinct shapes, E group 1 has one
    e = np.repeat([0, 1], 60)
    d = np.r_[np.repeat([0, 1], 30), np.repeat(2, 60)]                       # sin | u split E group 0
    Z = portraits(e, d, rng)
    Z[:, :, 1] = 0.0
    rows, *_ = analyse_set(Z, ["E", "P", "D"], "rms", CCFG, cfg)
    r = row(rows, "E+D")
    print(f"a refinement: k_E {r['k_E']}, k {r['k']}, homogeneity {r['homogeneity']:.2f}, "
          f"completeness {r['completeness']:.2f}")
    if not (r["homogeneity"] > 0.9 and r["completeness"] < 0.9):
        fails.append("a")

    # b: E groups {0,1}; D groups cut across them with equal weight
    e = np.tile([0, 1], 60)
    d = np.r_[np.repeat(2, 60), np.repeat(3, 60)]
    Z = portraits(e, d, rng)
    Z[:, :, 1] = 0.0
    Z[:, :, 2] *= 10.0                                                     # chromatin dominates
    rows, *_ = analyse_set(Z, ["E", "P", "D"], "rms", CCFG, cfg)
    r = row(rows, "E+D")
    print(f"b reorganisation: homogeneity {r['homogeneity']:.2f}, completeness {r['completeness']:.2f}")
    if not (r["homogeneity"] < 0.6 and r["completeness"] < 0.6):
        fails.append("b")

    # c: D shapes drawn independently of E: own chromatin is just another random chromatin
    e = np.repeat([0, 1, 3], 40)
    d = rng.permutation(np.repeat([0, 1, 2], 40))
    Z = portraits(e, d, rng, noise=0.2)
    Z[:, :, 1] = 0.0
    rows, *_ = analyse_set(Z, ["E", "P", "D"], "rms", CCFG, cfg)
    r = row(rows, "E+D")
    print(f"c independent chromatin: p_homogeneity {r['p_homogeneity']:.3f}, "
          f"p_completeness {r['p_completeness']:.3f}")
    if not (r["p_homogeneity"] > 0.01 and r["p_completeness"] > 0.01):
        fails.append("c")

    # d: observed beyond all nulls
    p, direction, _ = two_sided(10.0, rng.standard_normal(1000))
    print(f"d p formula: p {p:.6f} (expected {1 / 1001:.6f}), direction {direction}")
    if not (abs(p - 1 / 1001) < 1e-12 and direction == "above"):
        fails.append("d")

    # e: BH on known values: p = 0.01, 0.04, 0.03, 0.2 -> q = 0.04, 0.0533, 0.0533, 0.2
    q = bh(np.array([0.01, 0.04, 0.03, 0.2, np.nan]))
    expected = np.array([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])
    print(f"e BH: q {np.round(q, 4)}")
    if not (np.allclose(q[:4], expected) and np.isnan(q[4])):
        fails.append("e")

    h, c = compare(np.repeat([0, 1], 4), np.repeat([0, 1, 2, 3], 2))
    if not (abs(h - 1) < 1e-12 and c < 1):
        fails.append("compare argument order")

    print("FAILED: " + ", ".join(fails) if fails else "all checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
