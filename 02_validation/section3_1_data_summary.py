"""Section 3.1: data summary of the 101st and 114th Senates.

Reports the number of roll calls and senators (after excluding the two Hawaii senators who shared a seat in the
101st Senate) and the share of all senator-by-roll-call entries that are nonvotes.
Writes output/in_text/section3_1_data_summary.csv.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from m2pl.data import load_senate

config.OUTPUT.joinpath("in_text").mkdir(parents=True, exist_ok=True)
rows = []
for congress in config.CONGRESSES:
    senate = load_senate(congress)
    rows.append({"congress": congress, "senators": senate.n_senators, "roll_calls": senate.n_rollcalls,
                 "nonvote_percent": 100 * float(1 - senate.observed.mean())})
table = pd.DataFrame(rows)
table.to_csv(config.OUTPUT / "in_text" / "section3_1_data_summary.csv", index=False)
print(table.round(2).to_string(index=False))
