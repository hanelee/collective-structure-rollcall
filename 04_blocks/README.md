# 04_blocks: degree-corrected stochastic block model (Sections 3.4 and 3.5.2, Supplement S4)

Run from the package root. The DC-SBM is fitted to the positive part of the fitted network S (`results/fits/fit_S{c}.npz`).

| Script | Paper element | Outputs | Runtime |
|---|---|---|---|
| `01_fit_dcsbm.py --congress {101,114} [--workers 4]` | Supplement S4: DC-SBM estimation for K = 2..10 (10 searches per K, each from 1000 random + 1 spectral start; seeds `config.SEEDS["dcsbm_base_{c}"]` + 100 K + run) | `results/blocks/dcsbm_runs_S{c}.csv`, `dcsbm_summary_S{c}.csv`, `canonical_partitions_S{c}.csv`, `dcsbm_manifest_S{c}.csv` | about 14 minutes per Senate on 4 workers |
| `02_k_selection_figure.py` | Figure S1; Supplement S4 statistics (mean BIC by K, distinct partitions, disagreement between searches) | `output/figures/figureS1_dcsbm_bic_by_K.{pdf,png}`, `output/in_text/sectionS4_dcsbm_selection.csv` | seconds |
| `02b_block_tables_figures.py` | Table 7 and Figure 3 (101st, K = 6); Table 11 and Figure 4 (114th, K = 5) | `output/tables/table07_dcsbm_blocks_S101.{csv,tex}`, `table11_dcsbm_blocks_S114.{csv,tex}`, `output/figures/figure03_latent_loading_by_block_S101.{pdf,png}`, `figure04_latent_loading_by_block_S114.{pdf,png}`, `results/blocks/block_senators_S{c}.csv` | seconds |

K is the value with the lowest mean BIC over the 10 searches; the canonical partition for each K is the search with the highest log-likelihood.
Block labels in Tables 7 and 11 are the explicit lookup `BLOCK_LABELS` in `02b_block_tables_figures.py` (block order by mean positional extremity -> text label).
Library code: `m2pl/sbm.py` (DC-SBM fitting, BIC, disagreement), `m2pl/block_summaries.py` (composition, positional extremity, misclassification rates).
