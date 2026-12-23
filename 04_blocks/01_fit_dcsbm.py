"""Degree-corrected stochastic block model (Section 3.4, Section 3.5.2, Supplement S4): block estimation and choice of K.

The DC-SBM is fitted to the positive part of the fitted network S (results/fits/fit_S{c}.npz). For each K = 2..10 there are 10 repeated
searches (seed = base + 100 K + run, bases in config.SEEDS); each search runs a greedy single-senator-move maximization of the
log-likelihood from 1000 uniformly random partitions and one regularized spectral partition and keeps the best result.
K is chosen by the lowest mean BIC across the 10 searches (script 02_k_selection_figure.py); the canonical partition for each K is
the search with the highest log-likelihood.

Usage: python 04_blocks/01_fit_dcsbm.py --congress 101 [--workers 4]
Writes results/blocks/: dcsbm_runs_S{c}.csv, dcsbm_summary_S{c}.csv, canonical_partitions_S{c}.csv, dcsbm_manifest_S{c}.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl import sbm
from m2pl.data import load_fit, load_senate

K_MAX, RUNS, RESTARTS = 10, 10, 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--congress", type=int, required=True, choices=config.CONGRESSES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--restarts", type=int, default=RESTARTS)
    args = parser.parse_args()
    c = args.congress
    senate, fit = load_senate(c), load_fit(c)
    assert np.array_equal(np.asarray(fit["icpsr"]), senate.icpsr), "fit and roll call data list senators in a different order"
    a = sbm.positive_adjacency(fit["s"])
    base = config.SEEDS[f"dcsbm_base_{c}"]
    print(f"S{c}: {a.shape[0]} senators, {int(a.sum() / 2)} positive edges; seed base {base}; "
          f"{RUNS} searches x {args.restarts + 1} starts for K = 2..{K_MAX}", flush=True)
    jobs = [(k, run, base + 100 * k + run, a, args.restarts) for k in range(2, K_MAX + 1) for run in range(RUNS)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(sbm.run_one, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if i % 10 == 0:
                r = rows[-1]
                print(f"[{i}/{len(jobs)}] K={r['K']} run={r['run']} loglik={r['loglik']:.2f}", flush=True)
    runs = pd.DataFrame(rows).sort_values(["K", "run"]).reset_index(drop=True)
    runs.insert(0, "congress", c)
    summary = sbm.summarize_runs(runs)
    summary.insert(0, "congress", c)
    partitions, manifest = sbm.canonical_partitions(runs, senate)
    out = config.RESULTS / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / f"dcsbm_runs_S{c}.csv", index=False)
    summary.to_csv(out / f"dcsbm_summary_S{c}.csv", index=False)
    partitions.to_csv(out / f"canonical_partitions_S{c}.csv", index=False)
    manifest.to_csv(out / f"dcsbm_manifest_S{c}.csv", index=False)
    print(summary[["K", "bic_mean", "bic_sd", "distinct_partitions", "disagree_mean", "disagree_max"]].round(2).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
