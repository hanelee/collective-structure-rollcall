"""Intermediate results on the worst-predicted party-line votes (used by Sections 3.3.1, 3.4 and 3.5.2).

For each Senate, the ``failures.N_WORST`` party-line roll calls with the largest latent-only MAE are selected among
roll calls on which each party cast at least 5 votes. For every senator the script records the mean latent-only MAE
on these roll calls and the misclassification rate (share of the senator's votes on them that the latent-only
predictor gets wrong); both are defined for senators with at least 5 such votes.

Writes
  results/failures/senator_misclassification_S{101,114}.csv   senator, party, positional extremity, rates
  results/failures/latent_only_probabilities_S{101,114}.npz   latent-only and full-model Yea probabilities
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl import failures


def senator_table(inputs: dict) -> pd.DataFrame:
    senate = inputs["senate"]
    columns = failures.worst_party_line_columns(inputs)
    return pd.DataFrame({
        "icpsr": senate.icpsr, "name": senate.names, "party": senate.parties, "state": senate.states,
        "ideology_loading": inputs["ideology"], "positional_extremity": inputs["extremity"],
        "votes_on_worst_party_line": inputs["observed"][:, columns].sum(axis=1),
        "party_line_latent_mae": failures.senator_party_line_mae(inputs, columns),
        "misclassification_rate": failures.senator_misclassification_rate(inputs, columns),
    })


if __name__ == "__main__":
    config.ensure_dirs()
    out = config.RESULTS / "failures"
    out.mkdir(parents=True, exist_ok=True)
    for congress in config.CONGRESSES:
        inputs = failures.load_inputs(congress)
        table = senator_table(inputs)
        table.to_csv(out / f"senator_misclassification_S{congress}.csv", index=False)
        np.savez_compressed(out / f"latent_only_probabilities_S{congress}.npz", icpsr=inputs["senate"].icpsr,
                            latent_only=inputs["p_latent"].astype(np.float32), full=inputs["p_full"].astype(np.float32))
        print(f"S{congress}: {table.misclassification_rate.notna().sum()} senators with at least 5 votes on the "
              f"{failures.N_WORST} worst party-line roll calls")
