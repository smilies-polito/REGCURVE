"""
Preprocessing of the SHARE-seq mouse skin (late anagen) dataset.

Only the dataset-specific stages live here (`_load`, and the parsing part of
`_rna`); QC, annotation, GAGAM and the marker check are shared with the other
datasets in `preprocessing_utils`.
"""
from __future__ import annotations

import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix, vstack

try:
    from . import preprocessing_utils as pu
except ImportError:              # run as a script: python preprocessing/share_seq.py
    import preprocessing_utils as pu

DATA = os.path.join(pu.GRETA_HOME, "data", "share_seq")
GENOME_DIR = os.path.join(pu.GRETA_HOME, "data", "mm10")
OUT = os.path.join(pu.GRETA_HOME, "output", "share_seq")

CFG = dict(
    out=OUT,
    atac_counts=os.path.join(DATA, "GSM4156597_skin.late.anagen.counts.txt"),
    atac_barcodes=os.path.join(DATA, "GSM4156597_skin.late.anagen.barcodes.txt"),
    atac_peaks=os.path.join(DATA, "GSM4156597_skin.late.anagen.peaks.bed"),
    rna_counts=os.path.join(DATA, "GSM4156608_skin.late.anagen.rna.counts.txt"),
    annotation=os.path.join(DATA, "GSM4156597_skin_celltype.txt"),
    gtf=os.path.join(GENOME_DIR, "GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"),
    chr2acc=os.path.join(GENOME_DIR, "chr2acc"),
    ccre_cache=os.path.join(GENOME_DIR, "ccre"),
    genome="mm10",
    registry="v4",
    canonical_chroms=tuple([f"chr{i}" for i in range(1, 20)] + ["chrX", "chrY"]),
    # hair-follicle lineage: transit-amplifying cells and the three keratinocyte
    # fates they feed --- inner root sheath, hair shaft cuticle/cortex, medulla
    clusters=("TAC-1", "TAC-2", "IRS", "Hair Shaft-cuticle.cortex", "Medulla"),
    # scRNA-seq QC
    min_counts=500,
    min_genes=250,
    max_pct_mito=20.0,
    min_cells_per_gene=3,
    target_sum=1e4,
    rna_chunk_rows=2000,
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
    fig_titles=True,
    marker_genes={
        "TAC / proliferation": ["Shh", "Lef1", "Mki67", "Top2a", "Ccnd1"],
        "hair shaft cortex": ["Krt35", "Krt31", "Krt81", "Krt85", "Hoxc13"],
        "medulla": ["Msx2", "Dlx3", "Foxq1"],
        "IRS": ["Krt25", "Krt27", "Krt71", "Gata3"],
    },
)


def _commas_to_dots(bc: pd.Series | pd.Index) -> pd.Index:
    """Rewrite ``R1.01,R2.01,R3.06,P1.55`` as ``R1.01.R2.01.R3.06.P1.55``."""
    return pd.Index(pd.Series(np.asarray(bc, dtype=object))
                    .str.replace(",", ".", regex=False).to_numpy(), name="barcode")

def _read_annotation(cfg: dict = CFG) -> pd.DataFrame:
    """
    Read the cell-type table, indexed by ``rna.bc`` (the canonical cell id).

    Returns
    -------
    A frame indexed by ``rna.bc`` with columns ``atac.bc`` and ``celltype``.
    """
    ann = pd.read_csv(cfg["annotation"], sep="\t", dtype=str)
    ann = ann.set_index("rna.bc")
    dup = int(ann.index.duplicated().sum())
    if dup:
        pu.log(f"annotation: dropping {dup} duplicated rna.bc rows")
        ann = ann[~ann.index.duplicated()]
    ann.index.name = "barcode"
    return ann


def _load(cfg: dict = CFG) -> None:
    """
    Read the SHARE-seq peak matrix and restrict it to the hair-shaft lineage.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).

    Returns
    -------
    Nothing. Writes ``out/atac_raw.h5ad`` (raw counts, retained cells only) and
    the figure ``out/celltype_composition.png``.
    """
    ann = _read_annotation(cfg)
    pu.log(f"annotation: {len(ann)} cells, {ann['celltype'].nunique()} labels")

    bc = pd.Index(pd.read_csv(cfg["atac_barcodes"], sep="\t", header=None,
                              dtype=str)[0].to_numpy(), name="barcode")
    pu.log(f"ATAC matrix barcodes: {len(bc)}")

    overlap_rna = len(bc.intersection(ann.index))
    overlap_atac = len(bc.intersection(pd.Index(ann["atac.bc"].to_numpy())))
    pu.log(f"barcodes.txt matches rna.bc for {overlap_rna} cells, "
           f"atac.bc for {overlap_atac}")
    if overlap_rna < overlap_atac:
        raise ValueError("barcodes.txt appears to carry atac.bc, not rna.bc; "
                         "the barcode convention of this release has changed")
    if overlap_rna != len(bc):
        pu.log(f"  {len(bc) - overlap_rna} matrix barcodes are absent from the annotation")
    aligned = bool(len(bc) == len(ann) and (bc.to_numpy() == ann.index.to_numpy()).all())
    pu.log(f"barcodes.txt and the annotation are row-aligned: {aligned}")

    peaks = pd.read_csv(cfg["atac_peaks"], sep="\t", header=None,
                        names=["chrom", "chromStart", "chromEnd"],
                        dtype={"chrom": str, "chromStart": int, "chromEnd": int})
    peaks.index = pu.peak_names(peaks)
    width = (peaks["chromEnd"] - peaks["chromStart"]).to_numpy()
    pu.log(f"peaks: {len(peaks)} on {peaks['chrom'].nunique()} contigs, "
           f"width {width.min()}-{width.max()} bp")

    ann_in_matrix = ann.loc[bc.intersection(ann.index)]
    shared = pu.select_clusters(ann, ann_in_matrix, cfg["clusters"])

    keep = bc.isin(shared)
    new_idx = np.full(len(bc), -1, dtype=np.int64)
    new_idx[keep] = np.arange(int(keep.sum()))

    pu.log(f"reading {os.path.basename(cfg['atac_counts'])} (Matrix Market)")
    coo = mmread(cfg["atac_counts"])
    if coo.shape != (len(peaks), len(bc)):
        raise ValueError(f"matrix is {coo.shape}, expected "
                         f"{(len(peaks), len(bc))} (peaks x cells)")
    pu.log(f"  {coo.shape[0]} x {coo.shape[1]}, {coo.nnz} nonzeros")

    sel = keep[coo.col]
    X = csr_matrix((coo.data[sel].astype(np.float32),
                    (new_idx[coo.col[sel]], coo.row[sel])),
                   shape=(int(keep.sum()), len(peaks)))
    pu.log(f"  retained {X.nnz} of {coo.nnz} nonzeros ({X.nnz / coo.nnz:.1%})")
    del coo, sel

    atac = ad.AnnData(X=X, obs=pd.DataFrame(index=bc[keep]), var=peaks)
    atac.obs["celltype"] = pd.Categorical(ann.loc[atac.obs_names, "celltype"].values)
    atac.obs["atac_bc"] = ann.loc[atac.obs_names, "atac.bc"].values
    atac.write_h5ad(os.path.join(cfg["out"], "atac_raw.h5ad"))

    pu.style()
    fig = pu.fig_celltype_composition(
        ann_in_matrix, kept_types=cfg["clusters"], n_retained=len(shared),
        n_unannotated=int((~bc.isin(ann_in_matrix.index)).sum()),
        figsize=(4.6, 5.4), margin_x=0.20, show_zero_unannotated=False)
    pu.save_fig(fig, cfg["out"], "celltype_composition.png")


def _rna(cfg: dict = CFG) -> None:
    """
    Build the expression matrix from the dense counts table, then QC it.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the QC keys and
        `"rna_chunk_rows"`.

    Returns
    -------
    Nothing. Writes ``out/rna_raw.h5ad`` and ``out/rna.h5ad``, the latter with

    `.X`
        ``log1p(counts / size_factor * target_sum)``.
    `.layers['counts']`
        Raw counts.
    `.obs['total_counts']`, `.obs['n_genes_by_counts']`, `.obs['pct_counts_mt']`
        Per-cell QC statistics, named as
        :func:`scanpy.pp.calculate_qc_metrics` writes them.

    and the figure ``out/qc_rna.png``.
    """
    atac = pu.read_h5ad(cfg["out"], "atac_raw.h5ad")
    keep_cells = pd.Index(atac.obs_names)
    ann = _read_annotation(cfg)
    del atac

    with open(cfg["rna_counts"]) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    cell_cols = _commas_to_dots(pd.Index(header[1:]))
    pu.log(f"RNA counts: {len(cell_cols)} cell columns, first id {cell_cols[0]}")
    if cell_cols.duplicated().any():
        raise ValueError(f"{int(cell_cols.duplicated().sum())} duplicated barcodes "
                         "in the RNA header; column selection would be ambiguous")
    n_annot = len(cell_cols.intersection(ann.index))
    pu.log(f"  header matches rna.bc for {n_annot} of {len(cell_cols)} columns "
           f"({len(cell_cols) - n_annot} columns are not in the annotation)")

    want = pd.Index(keep_cells)
    present = cell_cols.isin(want)
    missing = len(want) - int(present.sum())
    if missing:
        raise ValueError(f"{missing} of the {len(want)} retained cells have no "
                         "column in the RNA counts table; expression and "
                         "accessibility cannot be joined for them")
    usecols = [0] + (np.flatnonzero(present) + 1).tolist()
    kept_ids = cell_cols[present]

    dtypes: dict = {header[0]: str}
    dtypes.update({header[i]: np.int32 for i in usecols[1:]})
    pu.log(f"  reading {len(usecols) - 1} columns in chunks of {cfg['rna_chunk_rows']} genes")

    blocks, gene_names, n_rows = [], [], 0
    reader = pd.read_csv(cfg["rna_counts"], sep="\t", usecols=usecols,
                         index_col=0, chunksize=cfg["rna_chunk_rows"],
                         dtype=dtypes)
    for chunk in reader:
        gene_names.extend(chunk.index.astype(str).tolist())
        blocks.append(csr_matrix(chunk.to_numpy(dtype=np.float32)))
        n_rows += len(chunk)
        if n_rows % (20 * cfg["rna_chunk_rows"]) == 0:
            pu.log(f"    {n_rows} genes read")
    Xg = vstack(blocks).tocsr()          # genes x cells
    del blocks
    pu.log(f"  parsed {Xg.shape[0]} genes x {Xg.shape[1]} cells, {Xg.nnz} nonzeros")

    rna = ad.AnnData(X=Xg.T.tocsr(),
                     obs=pd.DataFrame(index=pd.Index(kept_ids, name="barcode")),
                     var=pd.DataFrame(index=pd.Index(gene_names, name="gene")))
    del Xg
    rna.var_names_make_unique()
    rna.obs["celltype"] = pd.Categorical(ann.loc[rna.obs_names, "celltype"].values)
    rna.write_h5ad(os.path.join(cfg["out"], "rna_raw.h5ad"))
    pu.log(f"wrote rna_raw.h5ad {rna.shape}")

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
    parser.add_argument("--distal-distance-max", type=int, default=None,
                        help=f"GAGAM distal range in bp (default: {CFG['distal_distance_max']})")
    args = parser.parse_args()
    CFG["n_jobs"] = args.n_jobs
    if args.max_metacells is not None:
        CFG["max_metacells"] = args.max_metacells
    if args.out is not None:
        CFG["out"] = args.out
    if args.distal_distance_max is not None:
        CFG["distal_distance_max"] = args.distal_distance_max
    run(args.stage, CFG)
