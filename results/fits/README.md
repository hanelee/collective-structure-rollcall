# Stored fits

`fit_S101.npz` and `fit_S114.npz` are the fitted M2PL-Ising models (M = L + S) for the 101st and 114th Senates that
are used for every table and figure in the paper. Keys: `m`, `l`, `s` (J x J matrices, rows in the senator order of
`m2pl.data.load_senate(c).icpsr`), `gamma`, `rho` (selected penalties), `step_size`, `icpsr`, `iterations`, `converged`.

No script overwrites these files. `01_estimation/fit_selected_model.py` re-estimates them from the Voteview data at the
selected penalties and writes the result to `results/estimation/refit_S{c}.npz`; it prints the maximum absolute
differences from the stored fits. Measured agreement of the refit with the stored fits:

| Senate | refit settings | max abs diff M | L | S |
|---|---|---|---|---|
| 101st | tolerance 3e-5, from zero, 233 iterations | 0 | 0 | 0 |
| 114th | tolerance 1e-4, warm start from the cold-start fit at (gamma, rho) = (GAMMA_GRID[6], RHO_GRID[4]), 55 iterations | 1.4e-4 | 4.8e-6 | 1.3e-4 |

The 114th differences are of the order of the solver tolerance (1e-4).

