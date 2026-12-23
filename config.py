"""Paths, tuning-parameter grid and random seeds shared by every script.

All scripts are run from the repository root, e.g. ``python 02_validation/table1_predictive_accuracy.py``.
Each analysis section edits only its own block of ``SEEDS``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOTEVIEW = DATA / "voteview"          # downloaded by 00_download_voteview.py
EXTERNAL = DATA / "external"          # cosponsorship, committee, religion, veteran, geography, leadership
RESULTS = ROOT / "results"
FITS = RESULTS / "fits"               # fitted M2PL-Ising models (Section 2.2) used by all later analyses
OUTPUT = ROOT / "output"
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"

CONGRESSES = (101, 114)

# Estimation settings (Section 2.2 and Supplement S1).
GAMMA_GRID = np.geomspace(0.001, 0.05, 10)   # penalty gamma on the network component S
RHO_GRID = np.geomspace(0.1, 1.0, 10)        # penalty rho on the latent component L
STEP_SIZE = 10.0                              # ADMM step size (lambda in Supplement S1)
EDGE_CUTOFF = 1e-8                            # |s_ij| above this counts as an edge

# Random seeds. Every stochastic step in the package draws from one of these.
SEEDS = {
    # --- Section 3.2 : validation ---
    "table01_nominate_folds": 20260811,   # random assignment of senators to the five cross-validation folds
    # --- Section 3.3 / 3.5.1 : failures of the latent factor model ---
    "failure_tests": 20260820,         # permutation tests of Tables 5, 6 and 10 (10,000 draws)
    "codefection_tests": 20260822,     # co-defection permutation tests of Section 3.3.2 (5,000 draws)
    # --- Section 3.4 / 3.5.2 : degree-corrected stochastic block model ---
    # search seed = base + 100 * K + run (run = 0..9)
    "dcsbm_base_101": 101000,
    "dcsbm_base_114": 114000,
    "block_figure_jitter": 20260812,
}


def ensure_dirs() -> None:
    for path in (FITS, TABLES, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
