import os
import pygagam as pg
import numpy as np
import pandas as pd
import anndata as ad
import mudata as md
from matplotlib import colormaps
from matplotlib.colors import to_hex
from scipy.io import mmread
from scipy.sparse import csr_matrix, issparse, hstack, csc_matrix, diags, triu

SEED = 42
DATA = os.path.join(os.getcwd(), "data", "mouse_hair")
OUT =  os.path.join(os.getcwd(), "output", "mouse_hair")
os.makedirs(OUT, exist_ok=True)
INPUT_MUDATA = os.path.join(OUT, "greta_input.h5mu")

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#D55E00",
             "#0072B2", "#CC79A7", "#F0E442", "#000000"]
CFG = dict(
    atac_matrix=os.path.join(DATA, "GSM4156597_skin.late.anagen.counts.txt"),
    barcodes=os.path.join(DATA, "GSM4156597_skin.late.anagen.barcodes.txt"),
    peaks=os.path.join(DATA, "GSM4156597_skin.late.anagen.peaks.bed"),
    annotation=os.path.join(DATA, "GSM4156597_skin_celltype.txt"),
    gtf=os.path.join(DATA, "GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"),
    chr2acc=os.path.join(DATA, "chr2acc"),
    rna_h5ad=os.path.join(DATA, "rna.h5ad"),                # log-normalized expression
    membership=os.path.join(DATA, "membership.csv"),        # cells x terminal states, header
    pseudotime=os.path.join(DATA, "pseudotime.csv"),        # no header
    umap=None,                                              # optional; else rna.obsm["X_umap"]
    metadata=os.path.join(DATA, "metadata.tsv"),            # comma-separated despite the name
    genome="mm10",
    clusters=["IRS", "TAC-1", "TAC-2", "Medulla", "Hair Shaft-cuticle.cortex"],
    n_jobs=8,
    max_metacells=None,          # set e.g. 5000 if memory/time explode
    distal_distance_max=250_000,
    coaccess_threshold="mean",   
    check_genes=["Lef1", "Hoxc13", "Krt35", "Msx2"],
)

def anndata_to_frag_bc(x: str) -> str | None:
    """\
    Convert an ATAC barcode to the format used in the fragment file.

    The annotation stores ATAC barcodes as eight dot-separated fields
    (``R1.01.R2.01.R3.43.P1.08``); the fragment file joins them pairwise with
    commas (``R1.01,R2.01,R3.43,P1.08``).

    Parameters
    ----------
    x
        ATAC barcode as written in the cell-type annotation.

    Returns
    -------
    The barcode in fragment-file format, or `None` if `x` does not have exactly
    eight dot-separated fields.
    """ 
    parts = str(x).strip().split(".")
    if len(parts) != 8:
        return None
    return f"{parts[0]}.{parts[1]},{parts[2]}.{parts[3]},{parts[4]}.{parts[5]},{parts[6]}.{parts[7]}"

def _read(name: str | os.PathLike) -> ad.AnnData:
    """\
    Read an `.h5ad` file.

    Parameters
    ----------
    name
        Path to the `.h5ad` file.

    Returns
    -------
    The AnnData object stored in `name`.
    """ 
    return ad.read_h5ad(name)

def _load(cfg: dict, keep: list[str] | pd.Index) -> None:
    """\
    Load the scATAC-seq peak matrix and restrict it to the cells of interest.

    Cells are kept if they are annotated with one of the cell types in
    `cfg["clusters"]` and their RNA barcode is in `keep`. Peaks with no
    accessibility in the kept cells are removed, and the remaining peaks are
    sorted by chromosome and position.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the keys `"atac_matrix"`,
        `"barcodes"`, `"peaks"`, `"annotation"` and `"clusters"`.
    keep
        RNA barcodes of the cells available in the scRNA-seq data.

    Returns
    -------
    Nothing. Writes `OUT/atac_peaks.h5ad`, a cells × peaks AnnData with

    `.X`
        Raw accessibility counts.
    `.obs['celltype']`
        Annotated cell type (categorical).
    `.obs['atac_bc']`, `.obs['frag_bc']`
        ATAC barcode, as in the annotation and in fragment-file format.
    `.obs['n_peaks_acc']`
        Number of accessible peaks per cell.
    `.var['chrom']`, `.var['chromStart']`, `.var['chromEnd']`
        Peak coordinates.
    """ 
    keep = pd.Index(keep).astype(str)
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

    found = ann["rna.bc"].isin(atac.obs_names) & ann["rna.bc"].isin(keep)
    ann = ann[found].set_index("rna.bc")

    atac = atac[ann.index].copy()
    atac.obs["celltype"] = pd.Categorical(ann["celltype"].values)
    atac.obs["atac_bc"] = ann["atac.bc"].values

    atac.obs["frag_bc"] = [anndata_to_frag_bc(x) for x in ann["atac.bc"]]

    npc = np.asarray((atac.X > 0).sum(0)).ravel()
    atac = atac[:, npc > 0].copy()
    atac.obs["n_peaks_acc"] = np.asarray((atac.X > 0).sum(1)).ravel()

    atac.var["chromStart"] = atac.var["chromStart"].astype(int)
    atac.var["chromEnd"] = atac.var["chromEnd"].astype(int)
    order = atac.var.sort_values(["chrom", "chromStart", "chromEnd"], kind="mergesort").index
    atac = atac[:, order].copy()
    atac.write_h5ad(os.path.join(OUT, "atac_peaks.h5ad"))

def _annotate(cfg: dict = CFG) -> None:
    """\
    Annotate peaks with cCRE labels and compute peak co-accessibility.

    Reads `OUT/atac_peaks.h5ad`, labels each peak with the ENCODE SCREEN cCREs
    overlapping it (:func:`pygagam.pp.classify_peaks`) and computes
    peak–peak co-accessibility with CIRCE (:func:`pygagam.tl.coaccessibility`).
    Prints the share of peaks without cCRE, with a PLS and with a dELS label,
    checks that co-accessibility links are local (same chromosome, ≤ 500 kb)
    and prints the number of co-accessible pairs.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the keys `"genome"`,
        `"n_jobs"` and `"max_metacells"`.

    Returns
    -------
    Nothing. Writes `OUT/atac_annot.h5ad`, the input AnnData with

    `.var['cCRE_label']`
        cCRE labels of each peak, `;`-separated; empty if none.
    `.varp['atac_network']`
        Symmetric sparse peak × peak co-accessibility scores.
    `.uns['atac_network_links']`
        The same links as a table.
    `.obsm['X_lsi']`
        LSI embedding used to build the metacells.

    Raises
    ------
    AssertionError
        If fewer than 99% of the links join peaks on the same chromosome within
        500 kb, i.e. the co-accessibility matrix is not aligned with `.var`.
    """ 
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
    # Sanity check: we expect co-accessibility to happen between near peaks and CIRCE to produce local
    # connections: check for the links to either be on the same chromosome or located within a 500kB space
    # (500kB between the center of the peaks coordinates)
    u = triu(atac.varp["atac_network"], k=1).tocoo() # Coaccessibility matrix is symmetric
    chrom = atac.var.chrom.to_numpy()
    center = (atac.var.chromStart.to_numpy() + atac.var.chromEnd.to_numpy()) // 2
    near = (chrom[u.row] == chrom[u.col]) & (np.abs(center[u.row] - center[u.col]) <= 500000)
    print(f"links on same chromosome within 500 kb: {near.mean():.2%}")
    assert near.mean() > 0.99, "co-accessibility matrix is not aligned with atac.var"

    net = atac.varp["atac_network"]
    print(f"co-accessible pairs: {net.nnz // 2}, positive: {(net.data > 0).sum() // 2}")
    atac.write_h5ad(os.path.join(OUT, "atac_annot.h5ad"))

def _matrices(cfg: dict = CFG) -> None:
    """\
    Compute promoter, distal and total gene activities with pygagam.

    Reads `OUT/atac_annot.h5ad`, loads the gene models
    (:func:`pygagam.pp.load_genome`), assigns promoter peaks to genes
    (:func:`pygagam.tl.identify_promoter_peaks`) and computes, per cell and gene:

    - P: promoter activity (:func:`pygagam.tl.promoter_contribution`);
    - D: distal activity from co-accessible dELS peaks
      (:func:`pygagam.tl.enhancer_contribution`);
    - A: total activity, P + D.

    Activities are divided by a cell size factor (accessible peaks per cell over
    their median) and `log1p`-transformed: `P, D, A = log1p(raw / size_factor)`,
    with `A = log1p((P_raw + D_raw) / size_factor)`.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the keys `"gtf"`,
        `"chr2acc"`, `"genome"`, `"distal_distance_max"` and
        `"coaccess_threshold"`; all keys except `"check_genes"` are stored in
        `.uns['greta_gagam']`.

    Returns
    -------
    Nothing. Writes `OUT/promoter_pairs.csv` (one row per promoter peak and its
    gene) and `OUT/gagam_PDA.h5ad`, a cells × genes AnnData with

    `.X`, `.layers['A']`
        Total activity, `log1p((P_raw + D_raw) / size_factor)`.
    `.layers['P']`, `.layers['D']`
        Promoter and distal activity, `log1p(raw / size_factor)`.
    `.layers['P_raw']`, `.layers['D_raw']`
        Untransformed promoter and distal activity.
    `.obs['size_factor']`
        Cell size factor; the other `.obs` columns are copied from the peak data.
    `.var['n_cells_P']`, `.var['n_cells_D']`
        Number of cells with non-zero promoter / distal activity.
    `.var['has_enhancer_link']`
        Whether the distal activity is non-zero in at least one cell.
    `.uns['greta_transform']`, `.uns['greta_gagam']`
        Description of the transform and configuration of the run.
    """ 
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

    # Cell size factors used to normalise and remove sequencing depth. 
    s = atac.obs["n_peaks_acc"].to_numpy(dtype=np.float64)
    s = s / np.median(s)
    Sinv = diags(1.0 / s)
    P, D = (Sinv @ P_raw).tocsr(), (Sinv @ D_raw).tocsr()
    A = (P + D).tocsr()

    # Sanity check for log1p transformation we require all matrices values to be \geq 0
    for name, M in (("P", P), ("D", D)):
        assert M.nnz == 0 or M.data.min() >= 0, f"{name} has negative activities; log1p undefined"

    # A is log1p(P + D), not log1p(P) + log1p(D).
    P, D, A = P.log1p(), D.log1p(), A.log1p()

    out = ad.AnnData(X=A, obs=atac.obs.copy(), var=pd.DataFrame(index=genes))
    out.obs["size_factor"] = s
    out.layers.update(P=P, D=D, A=A, P_raw=P_raw, D_raw=D_raw)
    out.uns["greta_transform"] = "P, D, A = log1p(raw / size_factor); P_raw, D_raw untransformed"
    out.var["n_cells_P"] = np.asarray((P_raw > 0).sum(0)).ravel() # n cells with promoter count > 0 for every gene
    out.var["n_cells_D"] = np.asarray((D_raw > 0).sum(0)).ravel() # n cells with distal count > 0 for every gene
    out.var["has_enhancer_link"] = out.var["n_cells_D"] > 0 # the gene has an enhancer link if D>0 in at least a cell
    out.uns["greta_gagam"] = {k: str(v) for k, v in cfg.items() if k != "check_genes"} # metadata for GAGAM run
    out.write_h5ad(os.path.join(OUT, "gagam_PDA.h5ad"))

def _check(cfg: dict = CFG) -> None:
    """\
    Print summary statistics of the activity matrices.

    Reads `OUT/gagam_PDA.h5ad` and prints the number of genes, the share of
    genes with an enhancer link, with distal and promoter activity in at least
    5% of the cells, and the density of `P_raw` and `D_raw`.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Not used; kept for a uniform
        signature with the other steps.

    Returns
    -------
    Nothing. Prints to standard output.
    """ 

    g = _read(os.path.join(OUT, "gagam_PDA.h5ad"))
    v = g.var
    print(f"genes: {g.n_vars}")
    print(f"  with >=1 enhancer link         : {v.has_enhancer_link.mean():.1%}")
    print(f"  D non-zero in >=5% of cells    : {(v.n_cells_D >= 0.05 * g.n_obs).mean():.1%}")
    print(f"  P non-zero in >=5% of cells    : {(v.n_cells_P >= 0.05 * g.n_obs).mean():.1%}")
    for k in ["P_raw", "D_raw"]:
        X = g.layers[k]
        print(f"  density {k}: {X.nnz / np.prod(X.shape):.2%}")


def terminal_state_colors(lineages: list[str] | pd.Index) -> dict[str, str]:
    """\
    Assign a distinct color to each terminal state.

    Uses the colorblind-safe Okabe–Ito palette for up to 8 terminal states and
    `tab20` for up to 20.

    Parameters
    ----------
    lineages
        Names of the terminal states (lineages); must be unique.

    Returns
    -------
    Mapping from terminal-state name to hex color.

    Raises
    ------
    ValueError
        If the names are not unique or there are more than 20 terminal states.
    """ 
    lineages = [str(l) for l in lineages]
    if len(set(lineages)) != len(lineages):
        raise ValueError(f"terminal states are not unique: {lineages}")
    palette = OKABE_ITO if len(lineages) <= len(OKABE_ITO) else [to_hex(c) for c in colormaps["tab20"].colors]
    if len(lineages) > len(palette):
        raise ValueError(f"{len(lineages)} terminal states, but only {len(palette)} distinct colors available")
    return dict(zip(lineages, palette))

def _read_tables(cfg: dict = CFG) -> dict[str, pd.DataFrame | pd.Series]:
    """\
    Read the cell-level tables, indexed by RNA barcode.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the keys `"membership"`,
        `"pseudotime"`, `"metadata"` and, if set, `"umap"`.

    Returns
    -------
    Dictionary with

    `'membership'`
        Cells × lineages membership matrix (:class:`~pandas.DataFrame`).
    `'pseudotime'`
        Pseudotime of each cell (:class:`~pandas.Series`).
    `'metadata'`
        Cell metadata (:class:`~pandas.DataFrame`).
    `'umap'`
        Cells × 2 UMAP coordinates (:class:`~pandas.DataFrame`); only if
        `cfg["umap"]` is set.

    Raises
    ------
    AssertionError
        If a table contains duplicated cell barcodes.
    """ 
    member = pd.read_csv(cfg["membership"], sep=",", index_col=0, header=0)
    ptime = pd.read_csv(cfg["pseudotime"], sep=",", index_col=0, header=None).iloc[:, 0]
    meta = pd.read_csv(cfg["metadata"], sep=",", index_col=0)
    tables = dict(membership=member, pseudotime=ptime, metadata=meta)
    if cfg.get("umap"):
        tables["umap"] = pd.read_csv(cfg["umap"], sep="\t", index_col=0, header=None)
    for name, t in tables.items():
        t.index = t.index.astype(str)
        assert t.index.is_unique, f"{name}: duplicated cell barcodes"
    return tables


def _common_genes(rna: ad.AnnData, gagam: ad.AnnData) -> pd.Index:
    """\
    Genes shared by the expression and the GAGAM activity data.

    Prints the number of genes in each object and the number shared.

    Parameters
    ----------
    rna
        Gene expression AnnData.
    gagam
        GAGAM activity AnnData (output of `_matrices`).

    Returns
    -------
    Sorted index of the gene names present in both objects.

    Raises
    ------
    ValueError
        If the two objects share no gene names.
    """ 
    genes = pd.Index(sorted(set(rna.var_names.astype(str)) & set(gagam.var_names.astype(str))))
    print(f"genes: RNA {rna.n_vars}, GAGAM {gagam.n_vars}, shared {len(genes)}")
    if len(genes) == 0:
        raise ValueError("RNA and GAGAM share no gene names")
    return genes


def _as_sparse(X: np.ndarray | csr_matrix | csc_matrix) -> csr_matrix:
    """\
    Convert a matrix to CSR format.

    Parameters
    ----------
    X
        Dense array or sparse matrix.

    Returns
    -------
    `X` as a :class:`~scipy.sparse.csr_matrix`.
    """ 
    if issparse(X):
        return X.tocsr()
    X = np.asarray(X)
    return csr_matrix(X) 


TRANSFORM = "P, D, A = log1p(raw / size_factor); P_raw, D_raw untransformed"


def _assemble(cfg: dict, rna: ad.AnnData, path: str = INPUT_MUDATA) -> str:
    """\
    Build the GRETA input MuData from expression, GAGAM activities and cell tables.

    Keeps the cells present in every source and the genes shared by expression
    and GAGAM, checks that pseudotime and membership have no missing values, and
    writes one MuData with modalities

    - `'R'`: gene expression;
    - `'P'`: promoter activity, normalized and `log1p`-transformed;
    - `'D'`: distal activity, normalized and `log1p`-transformed;
    - `'A'`: total activity, normalized and `log1p`-transformed.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`). Uses the keys of
        :func:`_read_tables`.
    rna
        AnnData with `log1p`-transformed gene expression.
    path
        Where to write the MuData.

    Returns
    -------
    `path`. The MuData written there contains

    `.mod['P'].layers['raw']`, `.mod['D'].layers['raw']`
        Untransformed promoter and distal activity.
    `.obs['pseudotime']`
        Pseudotime of each cell; the metadata columns are added as well
        (prefixed with `meta_` when the name already exists).
    `.obsm['membership']`
        Cells × lineages membership matrix.
    `.obsm['X_umap']`
        UMAP coordinates, if available.
    `.uns['lineages']`
        Lineage names.
    `.uns['terminal_states']`
        Color of each lineage.
    `.uns['greta_gagam']`, `.uns['greta_transform']`
        GAGAM configuration and transform description.

    Raises
    ------
    ValueError
        If pseudotime or membership has missing values for kept cells.
    """ 
    gagam = _read(os.path.join(OUT, "gagam_PDA.h5ad"))
    tables = _read_tables(cfg)
    member, ptime = tables["membership"], tables["pseudotime"]

    sources = dict(RNA=rna.obs_names, GAGAM=gagam.obs_names,
                   **{k: t.index for k, t in tables.items()})
    cells = rna.obs_names

    # Check all RNA cells are present in tables and GAGAM.
    # Identify cells that are available in all sources if any is missing. 
    for name, idx in sources.items():
        missing = ~cells.isin(idx)
        print(f"{name:>10}: {len(idx)} cells, {missing.sum()} RNA cells absent")
        cells = cells[~missing]

    errors = []
    # Check for NaNs in pseudotime or lineage membership. 
    for name, bad in (("pseudotime", ptime.loc[cells].isna().to_numpy()),
                      ("membership", member.loc[cells].isna().any(axis=1).to_numpy())):
        if bad.any():
            errors.append(f"{name}: {bad.sum()} cells with missing values, "
                          f"e.g. {list(cells[bad][:5])}")
    if errors:
        raise ValueError("missing values in cell-level inputs:\n  " + "\n  ".join(errors))

    # Subset to common cells and genes. 
    genes = _common_genes(rna, gagam)
    r = rna[cells, genes]
    g = gagam[cells, genes]
    R = ad.AnnData(X=_as_sparse(r.X), obs=r.obs.copy(), var=r.var.copy())
    mods = {"R": R}
    for key in ("A", "P", "D"):
        mods[key] = ad.AnnData(X=csr_matrix(g.layers[key]), obs=g.obs.copy(), var=g.var.copy())
    mods["P"].layers["raw"] = csr_matrix(g.layers["P_raw"])
    mods["D"].layers["raw"] = csr_matrix(g.layers["D_raw"])

    mdata = md.MuData(mods)
    names = mdata.obs_names
    mdata.obs["pseudotime"] = ptime.loc[names].to_numpy(dtype=np.float64)
    meta = tables["metadata"]
    for col in meta.columns:
        if col in mdata.obs.columns:
            if col == "pseudotime" and not np.allclose(
                    pd.to_numeric(meta.loc[names, col], errors="coerce"), mdata.obs[col], equal_nan=True):
                print(f"warning: metadata column {col!r} differs from {cfg['pseudotime']}; "
                      f"keeping the latter and storing the former as meta_{col}")
            mdata.obs[f"meta_{col}"] = meta.loc[names, col].to_numpy()
        else:
            mdata.obs[col] = meta.loc[names, col].to_numpy()

    if "umap" in tables:
        mdata.obsm["X_umap"] = tables["umap"].loc[names].to_numpy(dtype=np.float64)
    elif "X_umap" in rna.obsm:
        mdata.obsm["X_umap"] = np.asarray(rna[names].obsm["X_umap"], dtype=np.float64)

    mdata.obsm["membership"] = member.loc[names].astype(np.float64)
    mdata.uns["lineages"] = list(member.columns.astype(str))
    mdata.uns["terminal_states"] = terminal_state_colors(mdata.uns["lineages"])
    mdata.uns["greta_gagam"] = dict(gagam.uns["greta_gagam"])
    mdata.uns["greta_transform"] = gagam.uns["greta_transform"]
    mdata.write(path)
    return path


def build_input(cfg: dict = CFG, rebuild: bool = False, path: str = INPUT_MUDATA) -> str:
    """\
    Build the GRETA input MuData, or reuse it if it already exists.

    If `path` exists and `rebuild` is `False`, nothing is computed. Otherwise
    the GAGAM steps (:func:`_load`, :func:`_annotate`, :func:`_matrices`,
    :func:`_check`) are run when `rebuild` is `True` or `OUT/gagam_PDA.h5ad`
    is missing, and the MuData is assembled with :func:`_assemble`.

    Parameters
    ----------
    cfg
        Configuration dictionary (see `CFG`).
    rebuild
        Recompute the GAGAM matrices and the MuData even if they exist.
    path
        Path of the input MuData to reuse or to write.

    Returns
    -------
    `path`, the location of the input MuData.
    """ 

    if os.path.exists(path) and not rebuild:
        return path

    np.random.seed(SEED)
    rna = _read(cfg["rna_h5ad"])
    if rebuild or not os.path.exists(os.path.join(OUT, "gagam_PDA.h5ad")):
        _load(cfg, rna.obs_names)
        _annotate(cfg)
        _matrices(cfg)
        _check(cfg)
    return _assemble(cfg, rna, path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="recompute GAGAM matrices and the MuData")
    build_input(CFG, rebuild=parser.parse_args().rebuild)
