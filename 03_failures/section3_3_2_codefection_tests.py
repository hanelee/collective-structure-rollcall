"""Section 3.3.2: permutation tests of stable co-defection within parties, 101st Senate.

(i)  On intra-party split roll calls, defector-defector edges of the fitted network S are stronger than
     defector-loyalist edges (share of party x roll-call units with ratio above one, mean ratio, 5,000 permutations).
(ii) On intra-party split roll calls, the correlation of latent-only prediction residuals is higher for connected than
     unconnected same-party senator pairs (mean difference by party, 5,000 permutations).
The two tests share one random number generator, used first for (i) and then for (ii).

Writes output/in_text/section3_3_2_codefection_tests.csv.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl import failures

if __name__ == "__main__":
    config.ensure_dirs()
    seed = config.SEEDS["codefection_tests"]
    print(f"seed {seed}")
    inputs = failures.load_inputs(101)
    rng = np.random.default_rng(seed)
    edges = failures.defector_edge_strength_test(inputs, rng)
    corr = failures.residual_correlation_test(inputs, rng)
    rows = [
        {"statistic": "party x roll-call units with at least 2 defectors and 1 loyalist", "value": edges["units"]},
        {"statistic": "share of units with defector-defector / defector-loyalist edge ratio above 1",
         "value": edges["share_ratio_above_one"]},
        {"statistic": "mean edge-strength ratio", "value": edges["mean_ratio"]},
        {"statistic": "median edge-strength ratio", "value": edges["median_ratio"]},
        {"statistic": "permutation p, mean edge-strength ratio (5000 permutations)", "value": edges["permutation_p"]},
    ]
    for r in corr:
        party = {"D": "Democrats", "R": "Republicans"}[r["party"]]
        rows += [
            {"statistic": f"{party}: connected pairs", "value": r["connected_pairs"]},
            {"statistic": f"{party}: unconnected pairs", "value": r["unconnected_pairs"]},
            {"statistic": f"{party}: mean residual correlation, connected pairs", "value": r["mean_corr_connected"]},
            {"statistic": f"{party}: mean residual correlation, unconnected pairs", "value": r["mean_corr_unconnected"]},
            {"statistic": f"{party}: mean difference in residual correlation", "value": r["gap_connected_minus_unconnected"]},
            {"statistic": f"{party}: permutation p (5000 permutations)", "value": r["permutation_p"]},
        ]
    table = pd.DataFrame(rows)
    table.to_csv(config.ROOT / "output" / "in_text" / "section3_3_2_codefection_tests.csv", index=False)
    print(table.to_string(index=False))
