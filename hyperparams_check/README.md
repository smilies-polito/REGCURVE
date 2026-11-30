# Hyperparameter check

This documents ivestigated whether the conclusions of the paper depend on three settings that we fixed: 
the number of spline basis functions $K$, the detection threshold that decides which curves are tested, and the
maximum distance at which a distal peak is linked to a gene. 

## 1. What was varied

One setting is changed at a time; everything else is the main analysis of the paper.

| Setting | Where it acts | Values tested | Paper |
|---|---|---|---|
| Number of basis functions $K$ | lineage domain and curve fit | 10, 15, 25, 30 | 20 |
| Detection threshold (share of lineage weight with non-zero signal needed to test a curve) | gene selection | 1%, 2%, 10% | 5% |
| Distal range (maximum distance between a distal peak and its gene, GAGAM) | promoter and distal accessibility | 50, 100, 500 kb | 250 kb |

Ten variants in total (`K10`, `K15`, `K25`, `K30`, `det0.01`, `det0.02`, `det0.1`, `dist50k`, `dist100k`,
`dist500k`), each run with both trajectory-inference tools (CellRank, Palantir) on the three lineages
(Hair Shaft, Medulla, IRS).

## 2. How each variant was run

Every variant goes through the whole chain of the paper, from the input to the clusters, with the
same settings as the main analysis:

- curve fit with $B = 10{,}000$ permutations (as in the paper);
- gene-level selection ($\alpha = 0.05$);
- L2 portraits, k-medoids with $k = 2–15$ chosen by silhouette;
- stability on 50 subsets of 80% of the genes.

Only what the changed setting affects is recomputed:

| Variant | Recomputed | Reused from the main analysis |
|---|---|---|
| $K$ | lineage domain, fit, everything downstream | input data, trajectory inference |
| Detection threshold | gene selection, everything downstream | input data, trajectory inference, domain, fit  |
| Distal range | promoter and distal accessibility, GRETA input, domain, fit, everything downstream | expression, trajectory inference |

## 3. What was compared

For each variant, TI tool and lineage, the genes with a distal link are compared with the main analysis:

| Measure | Question it answers |
|---|---|
| Jaccard index of the selected genes | Are the same genes selected? (1 = identical sets) |
| Adjusted Rand index (ARI) of the clusters, on the shared genes | Are genes grouped the same way? (1 = identical partitions) |
| Number of clusters $k$ and silhouette | Is the structure of the portraits the same? |
| Share of genes whose distal accessibility changes before expression | Is the main timing result preserved? |
| Spearman correlation of the gene-wise distal lags, on the shared genes | Is the order of the genes in time preserved? |

The full table is in `output/hyper/figures/hyper_share_seq.tsv`.

## 4. Results

Ranges over both TI tools and the three lineages (3D sets):

| Setting | Jaccard (genes) | ARI (clusters) | $k$ | Silhouette | Distal before expression | Spearman of distal lags |
|---|---|---|---|---|---|---|
| Paper | 1 | 1 | 2–5 | 0.34–0.38 | 54–63% | 1 |
| $K$ = 10–30 | 0.91–0.99 | 0.42–1.00 | 2–5 | 0.34–0.38 | 54–63% | 0.95–0.99 |
| Detection 1–10% | 0.80–0.90 | 0.41–0.92 | 2–5 | 0.31–0.45 | 52–64% | 1.00 |
| Distal range 50–500 kb | 0.48–0.79 | 0.17–0.93 | 2–7 | 0.35–0.39 | 54–62% | 0.69–0.88 |

Stable in every variant:

- The silhouette (0.31–0.45 against 0.34–0.38): portraits are as separated as in the paper.
- The share of genes whose distal accessibility changes before expression (52–64% against 54–63%):
  the timing result of the paper holds.
- The order of the genes by distal lag (Spearman 0.69–1.00).
- With $K$ = 10–30, almost the same genes are selected (Jaccard 0.91–0.99).

What changes:

- Lower ARI (about 0.4) when the number of clusters changes: the silhouette sometimes selects a
  different $k$ from the paper, with detection 1% or 2%, $k = 2$ instead of 5 along the Hair Shaft
  and IRS lineages. With $K$ = 10 or 25 (Palantir), $k = 5$ instead of 2 along the Medulla lineage.
  Comparing partitions with a different number of clusters lowers the ARI even when the genes are
  the same (Jaccard 0.82–0.98 in these cases).
- The distal range changes the 3D set: a shorter or longer range links distal peaks to different
  genes, so different genes enter the 3D set (Jaccard 0.48–0.79). The agreement is lowest along the
  Medulla lineage with 50 and 100 kb (ARI 0.17–0.25).

## 5. How to reproduce

From the `greta/` folder, with the main analysis already run (see the main `README.md`):

```bash
./greta.sh hyper            # one Slurm job per variant (list HYPER at the top of greta.sh)
./greta.sh hyper_figures    # comparison, once all variants are done
```

`hyper_figures` runs

```bash
python3 hyperparams_check/hyper_figure.py --main output/share_seq --hyper output/hyper --out output/hyper/figures
```

and writes to `output/hyper/figures/`:

- `hyper_share_seq.tsv`: every measure, for the main analysis and every variant;
- `figure_hyper_share_seq.{svg,pdf,png}`: one column per setting, one row per measure (selected genes,
  genes in the 3D set, $k$, silhouette, ARI with the paper, share of distal before expression);
  colour = lineage, line style = TI tool, grey band = setting of the paper.

Difference from the sweep: `greta.sh sweep` also varies $K$ (and the permutations, penalty and
lineage domain), but with $B = 1{,}000$ and only up to gene selection. This check uses $B = 10{,}000$,
as the paper, and runs the whole chain up to the clusters.
