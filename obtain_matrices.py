import os
import numpy as np
import pandas as pd
import pygagam as pg
import anndata as ad
from scipy.io import mmread
from scipy.sparse import csr_matrix, issparse, hstack, csc_matrix, diags, triu

SEED = 42
WD = os.getcwd()
DATA = os.path.join(WD, "data", "mouse_hair")
OUT= os.path.join(WD, "output", "mouse_hair")
os.makedirs(OUT, exist_ok=True)

CFG = dict(
    atac_matrix=os.path.join(DATA, "GSM4156597_skin.late.anagen.counts.txt"),
    barcodes=os.path.join(DATA, "GSM4156597_skin.late.anagen.barcodes.txt"),
    peaks=os.path.join(DATA, "GSM4156597_skin.late.anagen.peaks.bed"),
    annotation=os.path.join(DATA, "GSM4156597_skin_celltype.txt"),
    gtf=os.path.join(DATA, "GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"),
    chr2acc=os.path.join(DATA, "chr2acc"),
    rna_h5ad=None, 
    genome="mm10",
    clusters=["IRS", "TAC-1", "TAC-2", "Medulla", "Hair Shaft-cuticle.cortex"],
    n_jobs=8,
    max_metacells=None,          # set e.g. 5000 if memory/time explode
    distal_distance_max=250_000,
    coaccess_threshold="mean",   
    check_genes=["Lef1", "Hoxc13", "Krt35", "Msx2"],
)

def anndata_to_frag_bc(x):
    """This function turns atac barcodes into the same format as in the fragment file"""
    parts = str(x).strip().split(".")
    if len(parts) != 8:
        return None
    return f"{parts[0]}.{parts[1]},{parts[2]}.{parts[3]},{parts[4]}.{parts[5]},{parts[6]}.{parts[7]}"

def _read(name):
    return ad.read_h5ad(name)

def _load(cfg):
    barcodes = pd.read_csv(cfg["barcodes"], 
                        sep="\t", 
                        index_col=False, 
                        header=None)[0].astype(str).tolist()
    peaks = pd.read_csv(cfg["peaks"],    
                    sep="\t", 
                    header=None, 
                    usecols=[0, 1, 2],
                    names=["chrom", "chromStart", "chromEnd"]
        )
    peaks.index = (peaks.chrom + ":" + 
                    peaks.chromStart.astype(str) + "-"
                   + peaks.chromEnd.astype(str)
            )
    ann = pd.read_csv(cfg["annotation"], sep="\t", header=0)
    ann = ann[ann["celltype"].isin(cfg["clusters"])].drop_duplicates("rna.bc")

    X = csr_matrix(mmread(cfg["atac_matrix"])).T.tocsr()
    atac = ad.AnnData(X=X, 
        obs=pd.DataFrame(index=pd.Index(barcodes, name="rna_bc")),
        var=peaks)

    found = ann["rna.bc"].isin(atac.obs_names)
    ann = ann[found].set_index("rna.bc")

    atac = atac[ann.index].copy()
    atac.obs["celltype"] = pd.Categorical(ann["celltype"].values)
    atac.obs["atac_bc"] = ann["atac.bc"].values

    atac.obs["frag_bc"] = [anndata_to_frag_bc(x) for x in ann["atac.bc"]]

    npc = np.asarray((atac.X > 0).sum(0)).ravel()
    atac = atac[:, npc > 0].copy()
    atac.obs["n_peaks_acc"] = np.asarray((atac.X > 0).sum(1)).ravel()
    print(atac)
    print(atac.obs["celltype"].value_counts())

    atac.var["chromStart"] = atac.var["chromStart"].astype(int)
    atac.var["chromEnd"] = atac.var["chromEnd"].astype(int)
    order = atac.var.sort_values(["chrom", "chromStart", "chromEnd"], kind="mergesort").index
    atac = atac[:, order].copy()
    atac.write_h5ad(os.path.join(OUT, "atac_peaks.h5ad"))

def _annotate(cfg):
    atac = _read(os.path.join(OUT, "atac_peaks.h5ad"))
    pg.pp.classify_peaks(atac, genome=cfg["genome"]) 
    lab = atac.var["cCRE_label"]
    print("peaks with no cCRE:", f"{(lab == '').mean():.1%}")
    print("peaks carrying PLS :", f"{lab.str.contains('PLS').mean():.1%}")
    print("peaks carrying dELS:", f"{lab.str.contains('dELS').mean():.1%}")

    pg.tl.coaccessibility(atac, 
            genome=cfg["genome"], 
            n_jobs=cfg["n_jobs"],
            max_metacells=cfg["max_metacells"], 
            seed=SEED)
    u = triu(atac.varp["atac_network"], k=1).tocoo()
    chrom = atac.var.chrom.to_numpy()
    center = (atac.var.chromStart.to_numpy() + atac.var.chromEnd.to_numpy()) // 2
    near = (chrom[u.row] == chrom[u.col]) & (np.abs(center[u.row] - center[u.col]) <= 500_000)
    print(f"links on same chromosome within 500 kb: {near.mean():.2%}")
    assert near.mean() > 0.99, "co-accessibility matrix is not aligned with atac.var"

    net = atac.varp["atac_network"]
    print(f"co-accessible pairs: {net.nnz // 2}, positive: {(net.data > 0).sum() // 2}")
    atac.write_h5ad(os.path.join(OUT, "atac_annot.h5ad"))

def _matrices(cfg):
    atac = _read(os.path.join(OUT,"atac_annot.h5ad"))
    genome = pg.pp.load_genome(cfg["gtf"], cfg["chr2acc"], name=cfg["genome"])
    print("genes in genome:", len(genome.genes))
    pairs = pg.tl.identify_promoter_peaks(atac, genome)
    pairs.to_csv(os.path.join(OUT, "promoter_pairs.csv"), index=False)
    print(f"promoter pairs: {len(pairs)}  genes: {pairs.gene.nunique()}  "
        f"peaks: {pairs.peak.nunique()}")
    Pc = pg.tl.promoter_contribution(atac, pairs)
    Dc = pg.tl.enhancer_contribution(atac, pairs,
            distal_distance_max=cfg["distal_distance_max"],
            coaccess_threshold=cfg["coaccess_threshold"])
    genes = pd.Index(Pc.var_names)
    cells = atac.obs_names
    P_raw = csr_matrix(Pc[cells, genes].X, dtype=np.float32)
    d_idx = pd.Index(Dc.var_names).get_indexer(genes)
    Dd = csc_matrix(Dc[cells].X, dtype=np.float32)
    cols = [Dd[:, j] if j >= 0 else csc_matrix((len(cells), 1), dtype=np.float32) for j in d_idx]
    D_raw = hstack(cols).tocsr()

    s = atac.obs["n_peaks_acc"].to_numpy(dtype=np.float64)
    s = s / np.median(s)
    Sinv = diags(1.0 / s)
    P, D = (Sinv @ P_raw).tocsr(), (Sinv @ D_raw).tocsr()

    out = ad.AnnData(X=(P + D).tocsr(), obs=atac.obs.copy(), var=pd.DataFrame(index=genes))
    out.obs["size_factor"] = s
    out.layers.update(P=P, D=D, A=(P + D).tocsr(), P_raw=P_raw, D_raw=D_raw)
    out.var["n_cells_P"] = np.asarray((P_raw > 0).sum(0)).ravel()
    out.var["n_cells_D"] = np.asarray((D_raw > 0).sum(0)).ravel()
    out.var["has_enhancer_link"] = out.var["n_cells_D"] > 0
    out.uns["greta_gagam"] = {k: str(v) for k, v in cfg.items() if k != "check_genes"}
    out.write_h5ad(os.path.join(OUT, "gagam_PDA.h5ad"))
    print(out)

def _check(cfg):
    g = _read(os.path.join(OUT, "gagam_PDA.h5ad"))
    v = g.var
    print(f"genes: {g.n_vars}")
    print(f"  with >=1 enhancer link         : {v.has_enhancer_link.mean():.1%}")
    print(f"  D non-zero in >=5% of cells    : {(v.n_cells_D >= 0.05 * g.n_obs).mean():.1%}")
    print(f"  P non-zero in >=5% of cells    : {(v.n_cells_P >= 0.05 * g.n_obs).mean():.1%}")
    for k in ["P_raw", "D_raw"]:
        X = g.layers[k]
        print(f"  density {k}: {X.nnz / np.prod(X.shape):.2%}")

if __name__=="__main__":
    np.random.seed(SEED)
    rna = mu.read_h5mu(DATA, "mouse_hair.h5mu")

    _load(CFG, rna.obs_names) 
    _annotate(CFG)
    _matrices(CFG)
    _check(CFG)
