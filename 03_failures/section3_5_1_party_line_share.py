"""Section 3.5.1: party-line votes are more frequent in the 114th Senate and moderates are better predicted.

For both Senates: the number and share of party-line roll calls, the vote-type composition of all roll calls, the
mean latent-only MAE over roll calls of each type (all senators; roll calls on which each party cast at least
5 votes), and the latent-only party-line MAE of positionally moderate senators (the first row of Tables 5 and 10).

Writes output/in_text/section3_5_1_party_line_share.csv.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from m2pl import failures

if __name__ == "__main__":
    config.ensure_dirs()
    rows = []
    for congress in config.CONGRESSES:
        inputs = failures.load_inputs(congress)
        ranked = failures.ranked_roll_calls(inputs)
        n_rolls = len(inputs["types"])
        n_line = int((inputs["types"] == "party-line").sum())
        tests = failures.failure_hypothesis_tests(inputs)
        moderate = tests[tests.test.str.startswith("party-line") & (tests.model == "Latent only")].iloc[0]
        rows += [
            {"senate": congress, "statistic": "roll calls", "value": n_rolls},
            {"senate": congress, "statistic": "party-line roll calls", "value": n_line},
            {"senate": congress, "statistic": "share of roll calls that are party-line", "value": n_line / n_rolls},
            {"senate": congress, "statistic": "party-line MAE of positionally moderate senators, latent only",
             "value": moderate.mae_target},
        ]
        for vote_type in failures.VOTE_TYPES:
            members = ranked[ranked["type"] == vote_type]
            rows += [{"senate": congress, "statistic": f"{vote_type} roll calls (each party at least 5 votes)",
                      "value": len(members)},
                     {"senate": congress, "statistic": f"mean latent-only MAE, {vote_type} roll calls, all senators",
                      "value": float(members.latent_mae.mean())}]
    table = pd.DataFrame(rows)
    table.to_csv(config.ROOT / "output" / "in_text" / "section3_5_1_party_line_share.csv", index=False)
    print(table.to_string(index=False))
