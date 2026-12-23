# 02_validation: Sections 3.1 and 3.2 (data summary and validation), Table 9, Supplement S2

Run each script from the package root, e.g. `python 02_validation/table01_predictive_accuracy.py`. All scripts read the
fitted models in `results/fits/` and take a few seconds each. Shared code is in `m2pl/latent_factors.py` (loadings, bill factors,
correlations) and `m2pl/validation.py` (spatial benchmarks, dyadic regression, effective rank).

| Script | Paper element | Output | Runtime |
|---|---|---|---|
| `02_validation/section3_1_data_summary.py` | Section 3.1: roll calls, senators, nonvote shares | `output/in_text/section3_1_data_summary.csv` | < 1 min |
| `02_validation/table01_predictive_accuracy.py` | Table 1 and the 4.7 / 4.4 point accuracy gain | `output/tables/table01_predictive_accuracy.{csv,tex}`, `table01_all_models.csv` (adds in-sample NOMINATE and log loss), `output/in_text/section3_2_1_accuracy_gain.csv` | ~3 s |
| `02_validation/table02_03_latent_factors.py` | Tables 2 and 3 (101st) | `output/tables/table02_nominate_loadings.{csv,tex}`, `table03_bill_factors_party_shares.{csv,tex}` | ~1 s |
| `02_validation/section3_2_2_network_edges.py` | Section 3.2.2: edge counts and density of S (both Senates) | `output/in_text/section3_2_2_network_edges.csv` | ~1 s |
| `02_validation/table04_network_regression.py` | Table 4 and the effective-rank comparison | `output/tables/table04_network_regression.{csv,tex}`, `output/in_text/section3_2_2_effective_rank.csv` | ~10 s |
| `02_validation/tableS1_principal_axis_factors.py` | Supplement S2, Table S1 | `output/tables/tableS1_principal_axis_factors.{csv,tex}`, `tableS1_all_bases.csv` (also varimax) | ~1 s |
| `03_failures/table09_latent_factors_two_senates.py` | Table 9 (Section 3.5.1) | `output/tables/table09_latent_factors_two_senates.{csv,tex}` | ~1 s |

Notes
- Table 1: all columns are in-sample; the NOMINATE columns fit bill parameters to the evaluated votes. `table01_all_models.csv` also reports NOMINATE benchmarks with bill parameters estimated without a held-out fifth of the senators (random folds, seed `config.SEEDS["table01_nominate_folds"]`). The 101st NOMINATE scores come from the snapshot `data/external/nominate_S101.csv`.
- Factor signs are not identified. Table 2 and 3 orient A_2 (and theta_2) so that corr(NOMINATE dimension 1, A_2) > 0; Table 9
  orients A_1 the same way in both Senates, A_2 as in Table 3 for the 101st and as returned by varimax for the 114th; Table S1 orients
  theta_pr,1 to correlate negatively and theta_pr,2 positively with the chamber Yea share.
- Table 4: geographic neighbor is 12 minus the shortest-path distance between states on the state adjacency graph (same state = 12).
