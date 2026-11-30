# Dataset preprocessing

Description of the preprocessing of the SHARE-seq single-cell multiome dataset (scRNA-seq and scATAC-seq
profiled in the same cells), as run by `preprocessing/share_seq.py`. Figure references point to the
dataset preprocessing figure and to the trajectory-inference figures.

Abbreviations: TAC, transit-amplifying cells; IRS, inner root sheath; HS, hair shaft; cCREs, ENCODE candidate
cis-regulatory elements; PLS, promoter-like signature; dELS, distal enhancer-like signature; PCA,
principal component analysis; PCs, principal components; KNN, k-nearest neighbours; TI, trajectory
inference.

## SHARE-seq Late-Anagen Mouse Skin

SHARE-seq profiles of late-anagen mouse skin (Ma et al., 2020) and cell-type annotations were downloaded
from GEO. The TAC ("TAC-1", "TAC-2"), IRS, HS and "Medulla" cells were retained. This selection comprises
7,197 cells (preprocessing figure, panel a).

- scRNA-seq quality control: removed cells with fewer than 500 total counts, fewer than 250 detected
  genes or more than 20% mitochondrial reads. Genes detected in fewer
  than 3 cells were removed, reducing the gene set from 23,296 to 17,929. Counts were normalised to 10,000
  per cell and log-transformed.
- scATAC-seq: the matrix contains peaks on chromosomes 1–19 and X. It was restricted to the cells
  passing scRNA-seq quality control, and peaks accessible in none of these cells (1,090) were removed.
- After quality control the dataset comprises 6,444 cells.

Marker gene expression was examined in every cluster (preprocessing figure, panel c), and each of the five
annotations is supported by at least one specific marker. The "TAC-2" cluster already presents markers of
the IRS, with high values for *Krt27* and *Gata3*. This suggests that the "TAC-2" cluster lies between the
progenitor TAC cells and the differentiated IRS.

Peaks were labelled with ENCODE cCREs (SCREEN registry v4, genome mm10). Of all peaks, 6.2% overlap a PLS,
35.6% overlap a dELS, and 24.9% overlap no cCRE (preprocessing figure, panel b). Co-accessibility yielded 19,271,195
unique peak pairs, of which 18,861,217 have a positive score. In total, 13,997 genes were associated with
at least one promoter peak, and 11,292 of them (80.7%) also showed non-zero distal activity in at least one
cell. PCA was then applied to the
preprocessed scRNA-seq counts and the first 10 PCs were retained to compute the KNN graph, with 30
neighbours.

To identify the initial cell for TI, cells in the "TAC-1" cluster were ranked by the gene score of the
marker genes *Shh*, *Mki67*, *Top2a* and *Ccnd1* (preprocessing figure, panel e). The selected initial state is
highlighted in preprocessing figure, panel d.

## References

- Ma, S. et al. (2020). Chromatin potential identified by shared single-cell profiling of RNA and
  chromatin. *Cell*.
