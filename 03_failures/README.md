# 03_failures: failures of the latent factor model (Sections 3.3 and 3.5.1)

Run from the package root, e.g. `python 03_failures/table05_party_line_errors_S101.py`. Shared code: `m2pl/failures.py`.
Table 9 (latent factors in the two Senates) is produced by `table09_latent_factors_two_senates.py`.

| Script | Paper element | Output | Runtime |
|---|---|---|---|
| `table05_party_line_errors_S101.py` | Table 5 (3.3.1) | `output/tables/table05_party_line_errors.{csv,tex}` | ~30 s |
| `figure01_extremity_vs_error.py` | Figure 1 and its Spearman correlation / SE (3.3.1) | `output/figures/figure01_extremity_vs_error.{pdf,png}`, `output/in_text/section3_3_1_extremity_correlation.csv` | seconds |
| `table06_intra_party_errors.py` | Table 6 (3.3.2; 101st in the paper, 114th rows added) | `output/tables/table06_intra_party_errors.{csv,tex}` | ~1 min |
| `figure02_party_vote_splits.py` | Figure 2 and type composition of the 20 worst roll calls, both Senates (3.3.2) | `output/figures/figure02_party_vote_splits.{pdf,png}`, `output/in_text/section3_3_2_worst_bills_by_type.csv` | seconds |
| `section3_3_2_codefection_tests.py` | two co-defection permutation tests (3.3.2) | `output/in_text/section3_3_2_codefection_tests.csv` | ~7 min |
| `table10_party_line_errors_S114.py` | Table 10 (3.5.1) | `output/tables/table10_party_line_errors.{csv,tex}` | ~30 s |
| `section3_5_1_party_line_share.py` | party-line share, mean MAE by vote type, moderates' MAE (3.5.1) | `output/in_text/section3_5_1_party_line_share.csv` | ~1 min |
| `worst_party_line_votes.py` | inputs to Tables 7 and 11 | `results/failures/senator_misclassification_S{101,114}.csv`, `results/failures/latent_only_probabilities_S{101,114}.npz` | seconds |

Seeds (`config.SEEDS`): `failure_tests` = 20260820 (Tables 5, 6, 10); `codefection_tests` = 20260822 (Section 3.3.2 tests).
