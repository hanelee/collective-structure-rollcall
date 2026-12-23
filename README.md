# Replication package: Recovering Collective Structure in Congressional Voting: A Fused Latent Factor and Network Approach

This package reproduces every table, figure and quoted result of the paper and its Supplementary Materials: the M2PL-Ising model fitted
to the 101st and 114th Senates (Section 2), validation (Section 3.2), failures of the latent factor model (Section 3.3, 3.5.1), and the
degree-corrected stochastic block model (DC-SBM) analysis (Sections 3.4, 3.5.2).

## Quick start

```bash
pip install -r requirements.txt      # Python 3.11 or later
./run_all.sh                         # about 15 minutes; writes output/tables, output/figures, output/in_text
```

`run_all.sh` downloads the Voteview data, then runs every script from the package root. All analyses read the fitted models stored in
`results/fits/` and the DC-SBM partitions stored in `results/blocks/`. Two optional switches repeat the estimation steps:

| Switch | Repeats | Time |
|---|---|---|
| `REESTIMATE=1 ./run_all.sh` | penalty selection by BIC and refit of the model (Section 2.2) | about 25 minutes per run of both Senates with 4 processes |
| `REFIT_BLOCKS=1 ./run_all.sh` | DC-SBM estimation for K = 2..10 (Supplement S4) | about 15 minutes per Senate with 4 processes |

## Layout

| Folder | Content |
|---|---|
| `data/` | Voteview downloads (`data/voteview`, created by `00_download_voteview.py`), cosponsorship and other external network matrices, leadership rosters, DW-NOMINATE snapshot (`data/external`); see `data/README.md` |
| `m2pl/` | Library: ADMM estimator, data loading, latent-only prediction, DC-SBM, table helpers |
| `01_estimation/` | Section 2.2: penalty selection by BIC, refit, checks of the stored fits |
| `02_validation/` | Sections 3.1-3.2 and Supplement S2: Tables 1-4, S1 |
| `03_failures/` | Section 3.3 and 3.5.1: Tables 5, 6, 9, 10, Figures 1, 2, permutation tests |
| `04_blocks/` | Sections 3.4, 3.5.2 and Supplement S4-S5: DC-SBM, Tables 7, 8, 11, 12, S2, S3, Figures 3, 4, S1 |
| `results/` | Intermediate results: `fits/` (fitted models), `estimation/` (BIC grids), `blocks/` (DC-SBM runs and partitions), `failures/` |
| `output/` | `tables/` (CSV and LaTeX), `figures/` (PDF and PNG), `in_text/` (one CSV per section of quoted numbers) |

Each section folder has a README listing its scripts, the paper element each reproduces, and its outputs. File names carry the number used in
the paper (`table05_...`, `figure01_...`, `tableS3_...`); files in `output/in_text` carry the section number (`section3_3_2_...`).

## Paper element -> script

| Paper element | Script |
|---|---|
| Section 2.2 penalty selection (lowest BIC among rank-2 fits) | `01_estimation/select_penalties.py`, `fit_selected_model.py` |
| Section 3.1 data summary | `02_validation/section3_1_data_summary.py` |
| Table 1 | `02_validation/table01_predictive_accuracy.py` |
| Tables 2, 3 | `02_validation/table02_03_latent_factors.py` |
| Section 3.2.2 edge counts; Table 4; effective rank | `02_validation/section3_2_2_network_edges.py`, `table04_network_regression.py` |
| Table S1 | `02_validation/tableS1_principal_axis_factors.py` |
| Table 5, Figure 1 | `03_failures/table05_party_line_errors_S101.py`, `figure01_extremity_vs_error.py` |
| Table 6, Figure 2 | `03_failures/table06_intra_party_errors.py`, `figure02_party_vote_splits.py` |
| Section 3.3.2 co-defection permutation tests | `03_failures/section3_3_2_codefection_tests.py` |
| Table 9 | `03_failures/table09_latent_factors_two_senates.py` |
| Table 10, party-line shares (Section 3.5.1) | `03_failures/table10_party_line_errors_S114.py`, `section3_5_1_party_line_share.py` |
| DC-SBM estimation, Figure S1, Supplement S4 statistics | `04_blocks/01_fit_dcsbm.py`, `02_k_selection_figure.py` |
| Tables 7, 11, Figures 3, 4 | `04_blocks/02b_block_tables_figures.py` |
| Tables 8, 12, S2, S3 | `04_blocks/03_bill_drivers.py` |
| Block statistics quoted in Sections 3.4 and 3.5.2 | `04_blocks/04_block_statistics.py` |

## Randomness

Every random step uses `numpy.random.default_rng(seed)` with the seeds in `config.py` (`SEEDS`): permutation tests of Tables 5, 6, 10 and the
co-defection tests of Section 3.3.2, the cross-validation folds of the NOMINATE benchmarks in Table 1, the DC-SBM searches (seed = base + 100 K + run),
and the jitter of Figures 3 and 4. Estimation by ADMM has no random component.

## Reproducibility notes

- **Stored fits.** `results/fits/fit_S101.npz` and `fit_S114.npz` are the fitted models used for all results. `01_estimation/fit_selected_model.py`
  re-estimates them: the 101st is reproduced exactly; the 114th agrees to within solver tolerance (about 1e-4 in M and S). See `results/fits/README.md`.
- **Voteview vintage.** Voteview revises its exports; `data/voteview_checksums.csv` holds the checksums of the files used. DW-NOMINATE scores of the 101st
  Senate are stored in `data/external/nominate_S101.csv` as downloaded when the analysis was run.
- **Factor signs** are not identified; the orientation used in each table is stated in `02_validation/README.md`.
- Runtime of the default run is dominated by the co-defection tests (about 7 minutes), which loop over bills to keep the permutation draws identical.
