"""Refit the M2PL-Ising model at the selected penalties (Section 2.2) and compare with the stored fits.

The penalties (gamma, rho) are read from results/estimation/bic_grid_S{congress}.csv (the row flagged ``selected``).
Settings used to produce the stored fits in results/fits/:
  101st Senate: step size 10, tolerance 3e-5, at most 1500 iterations, started from zero.
  114th Senate: step size 10, tolerance 1e-4, at most 600 iterations, warm started from the cold-start fit at
                gamma = GAMMA_GRID[6], rho = RHO_GRID[4] (the warm start used on the penalty grid).
Writes results/estimation/refit_S{congress}.npz and prints the maximum absolute differences of M, L and S from
the stored fit results/fits/fit_S{congress}.npz. The stored fits are never overwritten.

Usage: python 01_estimation/fit_selected_model.py --congress {101,114}
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import time

import numpy as np

import config
from m2pl.admm import bic, edge_count, fit_admm, numerical_rank
from m2pl.data import load_senate

SETTINGS = {101: {"tol": 3e-5, "max_iter": 1500, "warm_start": False},
            114: {"tol": 1e-4, "max_iter": 600, "warm_start": True}}
BASE_POINT = (6, 4)


def selected_penalties(congress: int) -> tuple[float, float]:
    with open(config.RESULTS / "estimation" / f"bic_grid_S{congress}.csv", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["selected"] == "True"]
    assert len(rows) == 1, "exactly one grid point must be flagged as selected"
    return float(rows[0]["gamma"]), float(rows[0]["rho"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--congress", type=int, required=True, choices=config.CONGRESSES)
    args = parser.parse_args()
    started = time.time()
    senate = load_senate(args.congress)
    gamma, rho = selected_penalties(args.congress)
    setting = SETTINGS[args.congress]
    warm = None
    if setting["warm_start"]:
        base = fit_admm(senate.votes, senate.observed, float(config.GAMMA_GRID[BASE_POINT[0]]),
                        float(config.RHO_GRID[BASE_POINT[1]]), step=config.STEP_SIZE,
                        tol=setting["tol"], max_iter=setting["max_iter"])
        warm = (base[0], base[1], base[2], base[3])
    m, l, s, _, iterations, _, converged = fit_admm(
        senate.votes, senate.observed, gamma, rho, step=config.STEP_SIZE,
        tol=setting["tol"], max_iter=setting["max_iter"], warm=warm)
    iterations += 1
    print(f"Senate {args.congress}: gamma={gamma:.6g}, rho={rho:.6g}, tolerance {setting['tol']:g}, "
          f"{iterations} iterations, converged={converged}, rank {numerical_rank(l)}, edges {edge_count(s)}, "
          f"BIC {bic(l, s, senate.votes, senate.observed):.1f}")
    config.RESULTS.joinpath("estimation").mkdir(parents=True, exist_ok=True)
    np.savez(config.RESULTS / "estimation" / f"refit_S{args.congress}.npz", m=m, l=l, s=s, gamma=gamma, rho=rho,
             step_size=config.STEP_SIZE, icpsr=senate.icpsr, iterations=iterations, converged=converged)

    stored = np.load(config.FITS / f"fit_S{args.congress}.npz", allow_pickle=True)
    assert np.array_equal(stored["icpsr"], senate.icpsr)
    for name, new in (("M", m), ("L", l), ("S", s)):
        print(f"max |{name} - stored {name}| = {np.abs(new - stored[name.lower()]).max():.3e}")
    print(f"Elapsed {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
