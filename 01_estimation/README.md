# 01_estimation: fitting the M2PL-Ising model (Section 2.2, Supplement S1)

Run from the package root. `00_download_voteview.py` (package root) fetches the Voteview data first.

| Script | Paper element | Output | Runtime |
|---|---|---|---|
| `../00_download_voteview.py` | data (Section 3.1) | `data/voteview/S{101,114}_{members,votes,rollcalls}`; checks `data/voteview_checksums.csv` | seconds (files exist) |
| `select_penalties.py --congress C [--jobs N]` | penalty selection by BIC (Section 2.2, S1) | `results/estimation/bic_grid_S{C}.csv`, `selected_fit_S{C}.npz` | about 11-12 min per Senate with 4 processes (100 grid fits; a single-process run takes roughly 4 times as long) |
| `fit_selected_model.py --congress C` | refit at selected penalties | `results/estimation/refit_S{C}.npz`; prints differences from `results/fits/fit_S{C}.npz` | about 45 s per Senate |
| `check_fits.py` | sanity checks | printed PASS/FAIL | about 20 s |

## Selection rule
The model is fitted by ADMM (step size 10, tolerance 1e-4, at most 600 iterations) at each of the 10 x 10 points of
`config.GAMMA_GRID x config.RHO_GRID`, warm started from one cold-start fit at (GAMMA_GRID[6], RHO_GRID[4]). The BIC is
`m2pl.admm.bic`. The selected pair has the lowest BIC among converged fits with rank(L) = 2. Columns of `bic_grid_S{C}.csv`:
`gamma_index, rho_index, gamma, rho, rank, edges, converged, iterations, log_pseudolikelihood, bic, selected`.

Selected: 101st gamma = 0.013572, rho = 0.278256, BIC 38774.6 (13 converged rank-2 fits, next best 39032.7);
114th gamma = 0.0087876, rho = 0.16681, BIC 18683.5 (20 converged rank-2 fits, next best 18711.5).

## How the stored fits were produced
`results/fits/fit_S{C}.npz` are fits at the selected penalties. The 101st was fitted from zero with tolerance 3e-5 and at
most 1500 iterations; `fit_selected_model.py` reproduces it exactly. The 114th was fitted with tolerance 1e-4 and at most
600 iterations, warm started from a fit at (GAMMA_GRID[6], RHO_GRID[4]); the refit reproduces it up to the solver
tolerance (maximum absolute differences 1.4e-4 for M, 4.8e-6 for L and 1.3e-4 for S). See `results/fits/README.md`.
