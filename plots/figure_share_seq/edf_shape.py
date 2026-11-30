"""Share of straight-line fits (edf < 2.5) per axis among the axes entering the portraits (3D sets).
    python plots/figure_share_seq/edf_shape.py --root output/share_seq --tool cellrank"""
import argparse, glob, os
import anndata as ad
import numpy as np
import pandas as pd

CH = "alpha0.1_K20_beta10_qlo0.01_qhi0.99/regcurve/perm10000*/alpha0.05_det0.05_pvgene_confirmnone"
EV = "evaluation/" + CH + "/genesscreened_flattenfalse_axissigma_centremean_scalerms_grid50_splittrue/l2/kmedoids*/*ampw*"
FIT = "lineage_fit/alpha0.1_K20_beta10_qlo0.01_qhi0.99/regcurve/perm10000*"


def one(root, pat):
    f = glob.glob(os.path.join(root, pat)); assert len(f) == 1, f; return f[0]


ap = argparse.ArgumentParser(); ap.add_argument("--root"); ap.add_argument("--tool", default="cellrank"); a = ap.parse_args()
ev, fit = one(a.root, EV), one(a.root, FIT)
for lin in ("Hair_Shaft_cuticle.cortex", "Medulla", "TAC_2"):
    code = f"share_seq-{a.tool}-{lin}"
    g = pd.read_csv(os.path.join(ev, f"{code}__3d_genes.tsv"), sep="\t", index_col="gene")
    fo = ad.read_h5ad(os.path.join(fit, f"{code}.h5ad"), backed="r").obs.reindex(g.index)
    out = []
    for m in "EPD":
        used = g[f"used_{m}"].astype(str).str.lower().eq("true")
        edf = fo.loc[used, f"edf_{m}"].astype(float)
        lin_ = edf < 2.5
        uh, w = g.loc[used, f"u_half_{m}"], g.loc[used, f"width_{m}"]
        out.append(f"{m}: {int(lin_.sum())}/{int(used.sum())} = {lin_.mean():.2f} straight "
                   f"(their median u_half {uh[lin_].median():.2f}, width {w[lin_].median():.2f}; curved median edf {edf[~lin_].median():.1f})")
    print(lin, " | ".join(out))
