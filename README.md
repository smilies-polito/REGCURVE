# GRETA

This repository stores the code and the analyses of the paper

> **Joint Dynamics of Expression, Promoter and Distal Accessibility Along Differentiation Lineages**

This project describes how a gene changes along a differentiation lineage by fitting, on the same lineage
coordinate, three curves: gene expression ($E$), promoter accessibility ($P$) and distal accessibility
($D$). Together they form the portrait of the gene. Portraits are clustered, summarised by timing
descriptors that tell when chromatin changes with respect to expression, and used to test whether
chromatin adds information beyond expression. The paper applies GRETA to the SHARE-seq late-anagen
mouse hair follicle (Ma et al., 2020).

The repository contains everything needed to reproduce the results of the paper as well as additional
hyperparameters robustness check and preprocessing of the data.

**Contents**

1. [Data download](#data-download)
2. [Methods](#methods)
3. [Reproducibility](#reproducibility)
4. [References](#references)

## Data download

The analyses are applied to the SHARE-seq profiles of late-anagen mouse skin by Ma et al. (2020), in which
gene expression (scRNA-seq) and chromatin accessibility (scATAC-seq) are measured in the same cells.
Data is available from NCBI Gene Expression Omnibus (GEO) under series
[GSE140203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140203): the chromatin
accessibility of the skin sample is in [GSM4156597](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4156597)
and its gene expression in [GSM4156608](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4156608).
Genes are annotated with the NCBI RefSeq annotation of the mouse genome assembly GRCm38.p6 (mm10).

The commands below are those we used to download the data. Each block changes into its folder
first, because the files are written to the current directory.
The preprocessing (`preprocessing/share_seq.py`) reads the files from `data/share_seq/` and `data/mm10/` under these names.

**SHARE-seq data** (from `data/share_seq/`):

```bash
cd data/share_seq

curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin_celltype.txt.gz
curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.counts.txt.gz
curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.peaks.bed.gz
curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156608/suppl/GSM4156608_skin.late.anagen.rna.counts.txt.gz
curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.barcodes.txt.gz
curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.atac.fragments.bed.gz

gunzip GSM4156597_skin_celltype.txt.gz
gunzip GSM4156597_skin.late.anagen.barcodes.txt.gz
gunzip GSM4156597_skin.late.anagen.counts.txt.gz
gunzip GSM4156608_skin.late.anagen.rna.counts.txt.gz
gunzip GSM4156597_skin.late.anagen.peaks.bed.gz
gunzip GSM4156597_skin.late.anagen.atac.fragments.bed.gz
sort -k1,1 -k2,2n GSM4156597_skin.late.anagen.atac.fragments.bed > GSM4156597_skin.late.anagen.atac.fragments.sorted.bed
bgzip GSM4156597_skin.late.anagen.atac.fragments.sorted.bed
tabix -p bed GSM4156597_skin.late.anagen.atac.fragments.sorted.bed.gz
```

The files used by the preprocessing are the cell-type annotation (`*_skin_celltype.txt`), the peak
counts, barcodes and peaks of the chromatin accessibility (`GSM4156597_*`) and the gene counts
(`GSM4156608_*`). The ATAC fragments are not read by the pipeline and can be skipped.

**Mouse genome annotation** (from `data/mm10/`):

```bash
cd data/mm10

BASE=https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.26_GRCm38.p6

curl -fL -O "${BASE}/GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"
curl -fL -O "${BASE}/GCF_000001635.26_GRCm38.p6_assembly_structure/Primary_Assembly/assembled_chromosomes/chr2acc"

cat > .sha256 <<'SUMS'
9edd08041fb2b4085646b4c7c852f60f47a7ea65b3bd77d40a65e8d9ba3f3d22  GCF_000001635.26_GRCm38.p6_genomic.gtf.gz
de8843aafbe4eb668d91138e25cd95dc3f81bf6a793e43e515fea38c800ce8b5  chr2acc
SUMS
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum --check .sha256
else
    shasum -a 256 --check .sha256
fi
rm -f .sha256
```

The GTF gives the gene models and `chr2acc` maps chromosome names to RefSeq accessions. The ENCODE
SCREEN candidate cis-regulatory elements (cCREs, registry v4, mm10) used to label the peaks are
downloaded automatically by the preprocessing into `data/mm10/ccre/`.

The quality control, cell-type selection, cCRE labelling, peak co-accessibility and the construction of
the $E$, $P$ and $D$ matrices are described step by step, with the resulting numbers of cells, genes and
peaks, in [`preprocessing/README.md`](preprocessing/README.md).

## Methods

![Overview of the method](img/methods_overview.png)

**(a) Input.** Expression $E$ and, from the scATAC-seq peaks, promoter $P$ and distal $D$
accessibility per cell and gene, computed with GAGAM (Martini et al., 2022). Promoter peaks are
assigned to a single protein-coding gene; distal peaks are linked to a gene when they lie within 250 kb
of one of its promoter peaks and are co-accessible with it.

**(b) Trajectory inference and lineage domain.** CellRank (main analysis) and Palantir (comparison)
give the pseudotime $\tau$, the lineages and the membership $w_{c,l}$ of every cell to every lineage.
For each lineage, cells whose membership is below 10% of their maximum membership are excluded, and
the pseudotime is replaced by its weighted empirical distribution function $u_l \in [0, 1]$, so that the
same value of $u_l$ marks the same progress in every lineage.

**(c) Curve fitting and gene selection.** Each signal of each gene is fitted along $u_l$ with
$K = 20$ weighted, penalised cubic B-splines, the smoothing being chosen by REML for every gene, signal
and lineage. Curves with non-zero signal over at least 5% of the lineage weight are tested against a
constant with an F statistic and $B = 10{,}000$ permutations of the cells; p-values are combined per
gene (Simes) and corrected across genes (Benjamini–Hochberg). Genes with $q < 0.05$ are selected.

**(d) Portrait and timing descriptors.** The three curves of a selected gene, each scaled by its
residual standard deviation, form the portrait $\gamma(u)$; untested curves are set to zero. Each curve
is summarised by the position of its largest change $u^*$, its half-change point $u_{1/2}$, its
transition width and its return; the paired lag $\Delta^m = u^m_{1/2} - u^E_{1/2}$ tells whether
promoter or distal accessibility changes before ($\Delta < 0$) or after expression.

**(e) Clustering and contribution of chromatin.** Within each lineage, portraits are compared with the
$L_2$ distance after centring and scaling, and clustered with k-medoids, choosing $k \in \{2, \dots, 15\}$
by silhouette; stability is assessed on 50 subsets of 80% of the genes. To measure what chromatin adds,
the genes are also clustered on $E$, $E+P$ and $E+D$, and the partitions are compared with the
expression-only one against a null in which genes exchange their chromatin curves ($B = 1{,}000$,
Benjamini–Hochberg correction).

The analysis is restricted to the genes with a distal link (the 3D set: $E$, $P$, $D$). Full details are
given in the Methods and Appendix of the paper.

## Reproducibility

### 1. Software environment

All the code runs inside a single Apptainer (Singularity) image, so that the results do not depend on
the machine. The image holds the environment only; the `greta/` folder is bound into it at run time.

- Ubuntu 26.04, with the Ubuntu packages taken from a fixed snapshot (2026-11-03);
- Python packages at the exact versions of [`container/requirements.txt`](container/requirements.txt);
  anything not listed there is resolved with a publication cutoff (`--exclude-newer 2026-11-03`), so
  every build installs the same set;
- PETSc 3.25.4 and SLEPc 3.25.1 (used by CellRank), built from their release tags.

```bash
apptainer build container/greta.sif container/container.def
apptainer run --app versions container/greta.sif      # list of installed packages and versions
```

### 2. Running the analysis

[`greta.sh`](greta.sh) runs every step on a Slurm cluster. Each step submits its own jobs (one per
trajectory-inference tool where relevant) and reads the outputs of the previous steps. Set `PROJECT`
to the path of the `greta/` folder and `CONTAINER` to the image built above, then run the steps in this
order, each once the previous one has finished:

| Order | Command | What it does | Code | Output (under `output/share_seq/`) |
|---|---|---|---|---|
| 1 | `./greta.sh preprocess` | Quality control of RNA and ATAC; $E$, $P$, $D$ matrices with GAGAM | `preprocessing/share_seq.py` | `rna.h5ad`, `atac_*.h5ad`, `gagam_PDA.h5ad` |
| 2 | `./greta.sh ti` | Embedding and root cell; CellRank and Palantir; GRETA input file | `preprocessing/ti_*.py`, `preprocessing/build_mudata.py` | `greta_input_<tool>.h5mu` |
| 3 | `./greta.sh domain` | Lineage domains (Table 1) | `lineage.py` | `lineage_domain/` |
| 4 | `./greta.sh fit` | Curve fitting ($B = 10{,}000$) and gene selection | `lineage_fit.py`, `gene_labels.py` | `lineage_fit/`, `gene_labels/` |
| 5 | `./greta.sh downstream` | Portraits, distances, clustering, timing descriptors, stability | `portraits.py`, `distances.py`, `clustering.py`, `evaluation.py` | `portraits/`, `distances/`, `clusters/`, `evaluation/` |
| 6 | `./greta.sh chromatin` | Contribution of chromatin ($B = 1{,}000$) and Benjamini–Hochberg correction | `chromatin/structural.py`, `chromatin/structural_bh.py` | `chromatin_structure/`, `../chromatin_structure_bh/` |
| 7 | `./greta.sh figures` | Figures 1–3 of the paper and the share of straight fits | `plots/` | `lineage_figures/` |

`./greta.sh all` submits the steps in this order, each waiting for the previous one; it also runs the
fit sensitivity and the engine comparison described below. Running `./greta.sh` without arguments
prints the list of steps.

Every step writes its results in a folder named after its own settings, nested under the folder of the
results it read, so runs with different settings never overwrite each other. The results of the paper
come from this chain of settings (defined at the top of `greta.sh`):

| Step | Setting | Run folder |
|---|---|---|
| Lineage domain | $\alpha = 0.1$, $K = 20$, $u_l \in [0.01, 0.99]$ | `alpha0.1_K20_beta10_qlo0.01_qhi0.99` |
| Fit | $B = 10{,}000$, second-order penalty, 60 smoothing values, seed 0 | `regcurve/perm10000_nlam60_pen2_mass0.5_cond-none_seed0` |
| Gene selection | $q < 0.05$, detection 5%, gene-level p-values | `alpha0.05_det0.05_pvgene_confirmnone` |
| Portraits | centred, unit RMS, 50 points, 3D/2D split | `genesscreened_flattenfalse_axissigma_centremean_scalerms_grid50_splittrue` |
| Clustering | $L_2$, k-medoids, $k = 2$–15 | `l2/kmedoids_k2-15_init5_min10_seed0` |
| Evaluation | 50 subsets of 80% of the genes; 1,000 bootstrap samples for the cluster lags | `boot50_frac0.8_ampw_tol0.02_agree0.7_ret0.5_lagboot1000_seed0` |
| Contribution of chromatin | $B = 1{,}000$ | `eused_kselect_perm1000_boot20x0.8_seed0` |

The lineages are read from the data (the terminal states found by each tool), not fixed in the code:
Hair Shaft (`Hair_Shaft_cuticle.cortex`), Medulla and IRS (`TAC_2`). Every step is run with both
CellRank (main results) and Palantir (comparison).

### 3. Where the results of the paper are

| Paper | Code | Output (under `output/share_seq/`) |
|---|---|---|
| Figure 1 | `plots/methods_figure.py` | `lineage_figures/methods_overview.svg` |
| Figure 2 | `plots/figure_share_seq/figure_share_seq_results.py` | `lineage_figures/figure_share_seq_clusters.{pdf,svg,png}` |
| Figure 3 | `plots/figure_share_seq/figure_share_seq_results.py` | `lineage_figures/figure_share_seq_details.{pdf,svg,png}` |
| Table 1 (lineage domains) | `lineage.py` | `lineage_domain/<domain>/domain.tsv` |
| Table 2, gene selection | `gene_labels.py` | `gene_labels/<...>/` |
| Table 2, share of curves with $edf < 2.5$ | `plots/figure_share_seq/edf_shape.py` | printed |
| Table 2, clusters, silhouette, stability, cluster lags | `evaluation.py` | `evaluation/<...>/evaluation.tsv`, `<set>_clusters.tsv` |
| Table 2, contribution of chromatin | `chromatin/` | `../chromatin_structure_bh/<run>/structure_bh.tsv` |
| Descriptors of every gene | `evaluation.py` | `evaluation/<...>/<set>_genes.tsv` |

`<set>` is `share_seq-<tool>-<lineage>__3d`, the genes with a distal link analysed in the paper.

### 4. Additional analyses (not reported in the paper)

| Analysis | Command | Description |
|---|---|---|
| Other clustering techniques | run by `./greta.sh downstream` | Ward linkage on the $L_2$ distance, average linkage on an elastic distance, and `clustering_sensitivity.py` (other techniques at the same $k$, compared by ARI) |
| Fit sensitivity | `./greta.sh sweep` | Fit and gene selection repeated changing one setting at a time (number of permutations and seed, $K$, penalty order, smoothing grid, lineage-domain threshold), with $B = 1{,}000$; documented in `greta.sh` (`SWEEP`) |
| Other fitting engines | `./greta.sh engines` (after `sweep`) | The same model fitted with pyGAM and mgcv-rust, compared with ours; code in [`other_tests/`](other_tests/) |
| Hyperparameters | `./greta.sh hyper`, then `./greta.sh hyper_figures` | The whole chain repeated with $B = 10{,}000$ changing $K$, the detection threshold or the distal range; see [`hyperparams_check/README.md`](hyperparams_check/README.md) |

## References

> Ma, S., Zhang, B., LaFave, L. M., et al. (2020). Chromatin potential identified by shared
> single-cell profiling of RNA and chromatin. *Cell*, 183(4), 1103–1116.e20.
> https://doi.org/10.1016/j.cell.2020.09.056

> Martini, L., Bardini, R., Savino, A., Di Carlo, S. (2022). GAGAM v1.2: An improvement on peak
> labeling and Genomic Annotated Gene Activity Matrix construction. *Genes*, 14(1), 115.
> https://doi.org/10.3390/genes14010115
