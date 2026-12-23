"""Sanity checks of the stored fits in results/fits/ (Section 2.2), printed as PASS / FAIL.

For each Senate: rank of L is 2, L and S are symmetric, M = L + S to solver accuracy, the BIC of the stored fit
agrees (to 1 percent) with the selected BIC in results/estimation/bic_grid_S{c}.csv, the stored penalties equal the selected penalties, and the numbers of positive and negative edges are reported.

Usage: python 01_estimation/check_fits.py
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv

import numpy as np

import config
from m2pl.admm import bic, fit_admm, numerical_rank
from m2pl.data import load_fit, load_senate

SOLVER_SLACK = 1e-2             # M, L, S agree only up to the ADMM stopping tolerance
BIC_RELATIVE_TOLERANCE = 0.01   # relative tolerance of the BIC comparison
failures = 0


def report(ok: bool, message: str) -> None:
    global failures
    failures += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {message}")


def check_senate(congress: int) -> None:
    senate = load_senate(congress)
    fit = load_fit(congress)
    m, l, s = fit["m"], fit["l"], fit["s"]
    print(f"\nSenate {congress} ({senate.n_senators} senators, {senate.n_rollcalls} roll calls)")
    report(np.array_equal(fit["icpsr"], senate.icpsr), "fit rows follow the senator order of the data")
    report(numerical_rank(l) == 2, f"L has rank 2 (numerical rank {numerical_rank(l)})")
    report(max(np.abs(l - l.T).max(), np.abs(s - s.T).max()) < 1e-8,
           f"L and S are symmetric (max asymmetry {max(np.abs(l - l.T).max(), np.abs(s - s.T).max()):.1e})")
    report(np.abs(m - m.T).max() < SOLVER_SLACK, f"M is symmetric to solver accuracy (max asymmetry {np.abs(m - m.T).max():.1e})")
    report(np.abs(l + s - m).max() < SOLVER_SLACK, f"M = L + S to solver accuracy (max difference {np.abs(l + s - m).max():.1e})")
    report(np.linalg.eigvalsh((l + l.T) / 2).min() > -1e-8, "L is positive semi-definite")
    off = np.triu(s, 1)
    positive, negative = int((off > config.EDGE_CUTOFF).sum()), int((off < -config.EDGE_CUTOFF).sum())
    print(f"       edges: {positive} positive, {negative} negative, {positive + negative} in total")
    print(f"       stored penalties: gamma={float(fit['gamma']):.6g}, rho={float(fit['rho']):.6g}")
    with open(config.RESULTS / "estimation" / f"bic_grid_S{congress}.csv", newline="") as handle:
        selected = [r for r in csv.DictReader(handle) if r["selected"] == "True"][0]
    report(abs(float(fit["gamma"]) - float(selected["gamma"])) < 1e-9 * 1e3
           and abs(float(fit["rho"]) - float(selected["rho"])) < 1e-9 * 1e3,
           f"stored penalties equal the selected penalties (gamma={float(selected['gamma']):.6g}, "
           f"rho={float(selected['rho']):.6g})")
    stored_bic = bic(l, s, senate.votes, senate.observed)
    relative = abs(stored_bic - float(selected["bic"])) / float(selected["bic"])
    report(relative < BIC_RELATIVE_TOLERANCE,
           f"BIC of the stored fit {stored_bic:.1f} matches the selected BIC {float(selected['bic']):.1f} "
           f"(relative difference {relative:.1e})")


if __name__ == "__main__":
    for c in config.CONGRESSES:
        check_senate(c)
    print(f"\n{'All checks passed' if not failures else str(failures) + ' check(s) failed'}")
    sys.exit(1 if failures else 0)
