"""
Hyperparameter exploration on SHARE-seq (greta.sh step hyper): every variant against the main analysis.

A variant changes one setting of the main chain and is run in its own root <hyper>/<variant>/share_seq:
    K<n>        number of spline basis functions (lineage domain; main 20)
    det<x>      weighted detection needed to test an axis (gene labels; main 0.05)
    dist<n>k    GAGAM distal range (P/D matrices; main 250 kb)
Everything else is the main chain: B = 10000, pvgene labels, l2 portraits, k-medoids k = 2-15.

Per variant, tool, lineage and gene set (3d = enhancer link, 2d = none), from the outputs only:
    n_fitted, n_screened, n_tested_E/P/D      gene labels
    n_genes, k, silhouette, stability          evaluation (k-medoids, k by the main rule)
    jaccard                                    gene set compared with the main set
    ari                                        clusters compared with the main clusters, on shared genes
    frac_D_first, median_lag_D, rho_lag_D      paired lag of D w.r.t. E (rho: Spearman with the main, shared genes)
    lag_D_<marker>                             lag of the literature markers Wnt3 and Trps1
Writes <out>/hyper_share_seq.tsv and <out>/figure_hyper_share_seq.svg/.pdf/.png (3d sets; columns =
parameter, rows = statistic; colour = lineage, line style = TI tool; grey band = main setting).

    python3 hyperparams_check/hyper_figure.py --main <output>/share_seq --hyper <output>/hyper --out <output>/hyper/figures
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
DATASET = "share_seq"
TOOLS = ("cellrank", "palantir")
TOOL_NAME = {"cellrank": "CellRank", "palantir": "Palantir"}
LS = {"cellrank": "-", "palantir": "--"}
MK = {"cellrank": "o", "palantir": "s"}
LIN_COL = ("#4c72b0", "#c44e52", "#55a868")
MARKERS = ("Wnt3", "Trps1")
CHAIN = ("alpha0.1_K*_beta10_qlo0.01_qhi0.99/regcurve/perm10000*/alpha0.05_det*_pvgene_confirmnone")
LABELS = "gene_labels/" + CHAIN
EVAL = "evaluation/" + CHAIN + "/*centremean*/l2/kmedoids*/boot*_ampw_*"   
FAMILIES = (("K", "basis functions $K$", 20), ("det", "detection threshold", 0.05),
            ("dist", "distal range (kb)", 250))
PANELS = (("n_screened", "screened genes"), ("n_genes", "genes in the 3D set"), ("k", "clusters $k$"),
          ("silhouette", "silhouette"), ("ari", "ARI with the main clusters"),
          ("frac_D_first", "fraction D before E"))
NICE = {"share_seq": {"Hair_Shaft_cuticle.cortex": "Hair Shaft", "TAC_2": "TAC-2 (IRS)"}}
DOMAIN = "lineage_domain/alpha0.1_K20_beta10_qlo0.01_qhi0.99/domain.tsv"


def lineages(root: str, dataset: str, tool: str) -> list:
    """(lineage code, display name) of every adequate lineage of the tool, from the lineage-domain table."""
    d = pd.read_csv(os.path.join(root, DOMAIN), sep="\t")
    d = d[(d.tool == tool) & d.adequate.astype(str).str.lower().eq("true")]
    out = []
    for code, name in zip(d.code, d.lineage):
        lin = code[len(f"{dataset}-{tool}-"):]
        out.append((lin, NICE.get(dataset, {}).get(lin, name)))
    return sorted(out, key=lambda x: x[1])


def one(root, pattern):
    found = glob.glob(os.path.join(root, pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"{root}: expected one {pattern}, found {found}")
    return found[0]


def variant(name):
    """('K', 10) from 'K10', ('det', 0.01) from 'det0.01', ('dist', 50) from 'dist50k'."""
    m = re.fullmatch(r"(K|det|dist)([0-9.]+)k?", name)
    if not m:
        raise ValueError(f"unknown variant folder {name}")
    return m.group(1), float(m.group(2))


def load(root):
    """Per (tool, code, dim): label counts, clustering statistics and the per-gene table."""
    labels = pd.read_csv(os.path.join(one(root, LABELS), "gene_labels.tsv"), sep="\t").set_index("code")
    ev_dir = one(root, EVAL)
    ev = pd.read_csv(os.path.join(ev_dir, "evaluation.tsv"), sep="\t")
    out = {}
    for _, r in ev.iterrows():
        genes = pd.read_csv(os.path.join(ev_dir, f"{r.set}_genes.tsv"), sep="\t", index_col="gene")
        lab = labels.loc[r.code]
        out[(r.tool, r.code.split("-", 2)[2], r.dim)] = dict(
            stats=dict(n_fitted=lab.n_genes, n_screened=lab.n_screened, n_tested_E=lab.n_tested_E,
                       n_tested_P=lab.n_tested_P, n_tested_D=lab.n_tested_D, n_genes=r.n_genes, k=r.k,
                       silhouette=r.silhouette, stability=r.stability_mean_ari),
            genes=genes)
    return out


def compare(var, main):
    """Statistics of one variant set, with the comparisons against the main set."""
    s = dict(var["stats"])
    g, g0 = var["genes"], main["genes"]
    shared = g.index.intersection(g0.index)
    s["jaccard"] = len(shared) / len(g.index.union(g0.index))
    s["ari"] = adjusted_rand_score(g0.loc[shared, "cluster"], g.loc[shared, "cluster"]) if len(shared) > 1 else np.nan
    lag = g["lag_D"].dropna() if "lag_D" in g else pd.Series(dtype=float)
    s["frac_D_first"] = float((lag < 0).mean()) if len(lag) else np.nan
    s["median_lag_D"] = float(lag.median()) if len(lag) else np.nan
    if "lag_D" in g and "lag_D" in g0:
        both = pd.concat([g.loc[shared, "lag_D"], g0.loc[shared, "lag_D"]], axis=1).dropna()
        s["rho_lag_D"] = spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0] if len(both) > 2 else np.nan
    for m in MARKERS:
        s[f"lag_D_{m}"] = g.at[m, "lag_D"] if m in g.index and "lag_D" in g else np.nan
    return s


def table(main_root, hyper_root):
    main = load(main_root)
    rows = []
    for key, m in main.items():                                  
        for fam, _, base in FAMILIES:
            rows.append(dict(variant="main", family=fam, value=base, tool=key[0], lineage=key[1], dim=key[2],
                             **compare(m, m)))
    for d in sorted(glob.glob(os.path.join(hyper_root, "*", DATASET))):
        name = os.path.basename(os.path.dirname(d))
        fam, value = variant(name)
        try:
            var = load(d)
        except FileNotFoundError as e:
            print(f"skipped {name}: {e}")
            continue
        for key, v in var.items():
            if key in main:
                rows.append(dict(variant=name, family=fam, value=value, tool=key[0], lineage=key[1], dim=key[2],
                                 **compare(v, main[key])))
    return pd.DataFrame(rows).sort_values(["family", "value", "tool", "lineage", "dim"])


def figure(tab, names, out):
    t = tab[tab.dim == "3d"]
    lins = sorted(t.lineage.unique(), key=lambda c: names.get(c, c))
    fig, axes = plt.subplots(len(PANELS), len(FAMILIES), figsize=(6.22, 1.15 * len(PANELS) + 0.5),
                             squeeze=False)
    for j, (fam, title, base) in enumerate(FAMILIES):
        f = t[t.family == fam]
        values = sorted(f.value.unique())
        x = {v: i for i, v in enumerate(values)}
        for i, (stat, label) in enumerate(PANELS):
            ax = axes[i, j]
            if base in x:
                ax.axvspan(x[base] - 0.3, x[base] + 0.3, color="0.92", lw=0, zorder=0)
            for li, code in enumerate(lins):
                for tool in TOOLS:
                    r = f[(f.lineage == code) & (f.tool == tool)].sort_values("value")
                    if r.empty:
                        continue
                    ax.plot([x[v] for v in r.value], r[stat], LS[tool], marker=MK[tool], ms=3, lw=1,
                            color=LIN_COL[li % len(LIN_COL)], mec="white", mew=0.4)
            ax.set_xticks(range(len(values)), [f"{v:g}" for v in values], fontsize=5.5)
            ax.set_xlim(-0.5, len(values) - 0.5)
            ax.grid(axis="y", color="0.93", lw=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=5.5)
            if j == 0:
                ax.set_ylabel(label, fontsize=6)
            if i == 0:
                ax.set_title(title, fontsize=7)
    h = [plt.Line2D([], [], color=LIN_COL[li % len(LIN_COL)], lw=1.2) for li in range(len(lins))] + \
        [plt.Line2D([], [], color="0.3", ls=LS[tl], marker=MK[tl], ms=3, lw=1) for tl in TOOLS] + \
        [plt.Rectangle((0, 0), 1, 1, color="0.92")]
    lab = [names.get(c, c) for c in lins] + [TOOL_NAME[tl] for tl in TOOLS] + ["main setting"]
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=0.5, w_pad=0.8)
    stem = os.path.join(out, f"figure_hyper_{DATASET}")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{stem}.{ext}")
        print("saved", f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="main analysis root, <output>/share_seq")
    ap.add_argument("--hyper", required=True, help="variant roots, <output>/hyper")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tab = table(a.main, a.hyper)
    tab.to_csv(os.path.join(a.out, f"hyper_{DATASET}.tsv"), sep="\t", index=False)
    print("saved", os.path.join(a.out, f"hyper_{DATASET}.tsv"))
    names = {}
    for tool in TOOLS:
        names.update(dict(lineages(a.main, DATASET, tool)))
    figure(tab, names, a.out)


if __name__ == "__main__":
    main()
