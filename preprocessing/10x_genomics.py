from __future__ import annotations

import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread

try:
    from . import preprocessing_utils as pu
except ImportError:              # run as a script: python preprocessing/10x_genomics.py
    import preprocessing_utils as pu

DATA = os.path.join(pu.GRETA_HOME, "data", "10x_genomics")
GENOME_DIR = os.path.join(pu.GRETA_HOME, "data", "mm10")
OUT = os.path.join(pu.GRETA_HOME, "output", "10x_genomics")

CFG = dict(
    out=OUT,
    matrix_dir=os.path.join(DATA, "filtered_feature_bc_matrix"),
    annotation=os.path.join(DATA, "cell_annotations.tsv"),
    gtf=os.path.join(GENOME_DIR, "GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"),
    chr2acc=os.path.join(GENOME_DIR, "chr2acc"),
    ccre_cache=os.path.join(GENOME_DIR, "ccre"),
    genome="mm10",
    registry="v4",
    canonical_chroms=tuple([f"chr{i}" for i in range(1, 20)] + ["chrX", "chrY"]),
    clusters=("RG, Astro, OPC", "IPC", "V-SVZ", "Deeper Layer", "Upper Layer"),
    # scRNA-seq QC
    min_counts=500,
    min_genes=250,
    max_pct_mito=20.0,
    min_cells_per_gene=3,
    target_sum=1e4,
    # scATAC-seq QC
    min_cells_per_peak=1,
    # GAGAM
    tss_buffer_bp=500,
    distal_distance_max=250_000,
    coaccess_threshold="mean",
    metacell_k=50,
    max_metacells=None,
    # misc
    n_jobs=-1,
    fig_titles=False,
    check_genes=("Sox2", "Eomes", "Neurod2", "Aldh1l1", "Olig2"),
    marker_genes={
        "radial glia": ["Sox2", "Pax6", "Hes5", "Fabp7", "Slc1a3"],
        "cycling": ["Mki67", "Top2a", "Ccnd2"],
        "astrocyte": ["Aldh1l1", "Aqp4", "Gfap", "Sparcl1"],
        "OPC": ["Olig1", "Olig2", "Pdgfra", "Cspg4"],
        "intermediate progenitor": ["Eomes", "Neurog2", "Btg2", "Insm1"],
        "neuroblast": ["Neurod1", "Neurod2", "Sox11", "Dcx"],
        "deeper layer": ["Bcl11b", "Fezf2", "Tle4", "Foxp2"],
        "upper layer": ["Satb2", "Cux1", "Cux2", "Rorb"],
    },
)


def _load(cfg: dict = CFG) -> None:
    """
    Read the 10x matrix, split the two modalities and attach the cell annotations.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Writes ``out/rna_raw.h5ad`` and ``out/atac_raw.h5ad`` (raw counts,
    annotated cells only) and the figure ``out/celltype_composition.png``.
    """
    out = cfg["out"]
    mdir = cfg["matrix_dir"]
    features = pd.read_csv(
            os.path.join(mdir, "features.tsv.gz"),
            sep="\t", header=None,
            names=["id", "name", "feature_type", "chrom", "chromStart", "chromEnd"],
            dtype={"chrom": str}
    )
    barcodes = pd.read_csv(
            os.path.join(mdir, "barcodes.tsv.gz"),
            sep="\t",
            header=None)[0].astype(str)
    pu.log(f"features {len(features)}, barcodes {len(barcodes)}")
    pu.log("feature types: " + ", ".join(
        f"{k}={v}" for k, v in features["feature_type"].value_counts().items()))

    X = mmread(os.path.join(mdir, "matrix.mtx.gz")).T.tocsr()
    assert X.shape == (len(barcodes), len(features)), "matrix does not match features/barcodes"

    is_gex = (features["feature_type"] == "Gene Expression").to_numpy()
    is_atac = (features["feature_type"] == "Peaks").to_numpy()

    ann = pd.read_csv(cfg["annotation"], sep="\t", index_col=0)
    ann.index = ann.index.astype(str)
    ann = ann[~ann.index.duplicated()]
    bc = pd.Index(barcodes.to_numpy(), name="barcode")
    shared = bc.intersection(ann.index)
    pu.log(f"barcodes: matrix {len(bc)}, annotated {len(ann)}, shared {len(shared)}; "
           f"matrix-only {len(bc.difference(ann.index))}, annotation-only "
           f"{len(ann.index.difference(bc))}")

    ann_in_matrix = ann.loc[shared]
    shared = pu.select_clusters(ann, ann_in_matrix, cfg["clusters"])
    keep = bc.isin(shared)

    # expression
    rna = ad.AnnData(
        X=X[keep][:, is_gex].copy(),
        obs=pd.DataFrame(index=bc[keep]),
        var=features.loc[is_gex, ["id", "name", "chrom", "chromStart", "chromEnd"]]
                    .set_index("name"))
    rna.var_names_make_unique()
    rna.obs["celltype"] = pd.Categorical(ann.loc[rna.obs_names, "celltype"].values)

    # accessibility
    peaks = features.loc[is_atac, ["chrom", "chromStart", "chromEnd"]].copy()
    peaks.index = pu.peak_names(peaks)
    atac = ad.AnnData(X=X[keep][:, is_atac].copy(),
                      obs=pd.DataFrame(index=bc[keep]), var=peaks)
    atac.obs["celltype"] = rna.obs["celltype"].values

    for a, name in ((rna, "rna_raw.h5ad"), (atac, "atac_raw.h5ad")):
        a.write_h5ad(os.path.join(out, name))

    pu.style()
    fig = pu.fig_celltype_composition(
        ann_in_matrix, kept_types=rna.obs["celltype"].value_counts().index,
        n_retained=len(shared),
        n_unannotated=int((~bc.isin(ann_in_matrix.index)).sum()),
        figsize=(4.6, 3.2), margin_x=0.16, show_zero_unannotated=True)
    pu.save_fig(fig, out, "celltype_composition.png")


def _rna(cfg: dict = CFG) -> None:
    """
    Quality-control and log1p-normalise the expression matrix written by `_load`
    (see :func:`preprocessing_utils.qc_normalise_rna` for the outputs).
    """
    rna = pu.read_h5ad(cfg["out"], "rna_raw.h5ad")
    pu.qc_normalise_rna(rna, cfg)


STAGES = pu.make_stages(load=_load, rna=_rna)


def run(stage: str = "all", cfg: dict = CFG) -> None:
    """Run one stage (a key of `STAGES`), or every stage in order with ``"all"``."""
    pu.run(STAGES, stage, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=list(STAGES) + ["all"],
                        help="stage to run (default: all)")
    parser.add_argument("--n-jobs", type=int, default=CFG["n_jobs"],
                        help="workers for co-accessibility")
    parser.add_argument("--max-metacells", type=int, default=None,
                        help="cap the number of metacells if memory is the binding constraint")
    parser.add_argument("--out", type=str, default=None,
                        help=f"output folder (default: {CFG['out']})")
    args = parser.parse_args()
    CFG["n_jobs"] = args.n_jobs
    if args.max_metacells is not None:
        CFG["max_metacells"] = args.max_metacells
    if args.out is not None:
        CFG["out"] = args.out
    run(args.stage, CFG)
