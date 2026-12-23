"""Penalty selection (Section 2.2 and Supplement S1): lowest BIC among converged rank-2 fits.

The M2PL-Ising model is fitted by ADMM (step size 10, tolerance 1e-4, at most 600 iterations) at every point of the
10 x 10 grid of (gamma, rho) = config.GAMMA_GRID x config.RHO_GRID. Every fit is warm started from one cold-start fit
(zero initial values, same settings) at gamma = GAMMA_GRID[6], rho = RHO_GRID[4]. The BIC of Supplement S1 is
computed by ``m2pl.admm.bic`` (log pseudolikelihood over cast votes, N = number of roll calls, parameters = J K - K(K-1)/2
plus the nonzero upper-triangle entries of S including the diagonal, K = numerical rank of L). The selected penalty
pair is the one with the lowest BIC among converged fits with rank(L) = 2.

Writes
  results/estimation/bic_grid_S{congress}.csv      one row per grid point
  results/estimation/selected_fit_S{congress}.npz  matrices m, l, s of the selected fit and its penalties

Usage: python 01_estimation/select_penalties.py --congress {101,114} [--jobs N]
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config
from m2pl.admm import bic, edge_count, fit_admm, log_pseudolikelihood, numerical_rank
from m2pl.data import load_senate

TOLERANCE = 1e-4
MAX_ITERATIONS = 600
BASE_POINT = (6, 4)          # grid indices of the cold-start fit used to warm start every grid point

_SENATE = None
_WARM = None


def _initialise(congress, warm):
    global _SENATE, _WARM
    _SENATE = load_senate(congress)
    _WARM = warm


def _fit_grid_point(task):
    i, j = task
    senate = _SENATE
    gamma, rho = float(config.GAMMA_GRID[i]), float(config.RHO_GRID[j])
    m, l, s, _, iterations, _, converged = fit_admm(
        senate.votes, senate.observed, gamma, rho, step=config.STEP_SIZE,
        tol=TOLERANCE, max_iter=MAX_ITERATIONS, warm=_WARM)
    row = {"gamma_index": i, "rho_index": j, "gamma": gamma, "rho": rho, "rank": numerical_rank(l),
           "edges": edge_count(s), "converged": bool(converged), "iterations": int(iterations) + 1,
           "log_pseudolikelihood": log_pseudolikelihood(l + s, senate.votes, senate.observed),
           "bic": float(bic(l, s, senate.votes, senate.observed))}
    return row, (m, l, s)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--congress", type=int, required=True, choices=config.CONGRESSES)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    started = time.time()
    senate = load_senate(args.congress)
    print(f"Senate {args.congress}: {senate.n_senators} senators, {senate.n_rollcalls} roll calls")

    base = fit_admm(senate.votes, senate.observed, float(config.GAMMA_GRID[BASE_POINT[0]]),
                    float(config.RHO_GRID[BASE_POINT[1]]), step=config.STEP_SIZE,
                    tol=TOLERANCE, max_iter=MAX_ITERATIONS)
    warm = (base[0], base[1], base[2], base[3])
    print(f"Cold-start fit at gamma={config.GAMMA_GRID[BASE_POINT[0]]:.6g}, rho={config.RHO_GRID[BASE_POINT[1]]:.6g}: "
          f"{base[4] + 1} iterations, converged={base[6]}")

    tasks = [(i, j) for i in range(len(config.GAMMA_GRID)) for j in range(len(config.RHO_GRID))]
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_initialise,
                             initargs=(args.congress, warm)) as pool:
        for task, (row, fit) in zip(tasks, pool.map(_fit_grid_point, tasks)):
            results[task] = (row, fit)
            print(f"  gamma={row['gamma']:.6g} rho={row['rho']:.6g} rank={row['rank']} edges={row['edges']} "
                  f"converged={row['converged']} BIC={row['bic']:.1f}", flush=True)

    rows = [results[t][0] for t in tasks]
    eligible = [r for r in rows if r["rank"] == 2 and r["converged"]]
    if not eligible:
        raise RuntimeError("No converged rank-2 fit on the grid")
    ranked = sorted(eligible, key=lambda r: r["bic"])
    best = ranked[0]
    for r in rows:
        r["selected"] = r is best

    out = config.RESULTS / "estimation"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"bic_grid_S{args.congress}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    m, l, s = results[(best["gamma_index"], best["rho_index"])][1]
    np.savez(out / f"selected_fit_S{args.congress}.npz", m=m, l=l, s=s, gamma=best["gamma"], rho=best["rho"],
             bic=best["bic"], step_size=config.STEP_SIZE, icpsr=senate.icpsr)

    print(f"\n{len(eligible)} converged rank-2 fits of {len(rows)}")
    print(f"Selected: gamma={best['gamma']:.6g}, rho={best['rho']:.6g}, BIC={best['bic']:.1f}, edges={best['edges']}")
    if len(ranked) > 1:
        print(f"Next best BIC {ranked[1]['bic']:.1f} (margin {ranked[1]['bic'] - best['bic']:.1f})")
    print(f"Elapsed {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
