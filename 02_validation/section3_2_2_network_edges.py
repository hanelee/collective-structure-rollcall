"""Section 3.2.2: edges of the fitted network S.

Counts the edges (nonzero off-diagonal pairs |s_ij| > config.EDGE_CUTOFF), positive and negative edges, and the edge
density for the 101st and 114th Senates.
Writes output/in_text/section3_2_2_network_edges.csv.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl.data import load_fit, load_senate

rows = []
for congress in config.CONGRESSES:
    s = load_fit(congress)["s"]
    assert np.array_equal(load_fit(congress)["icpsr"], load_senate(congress).icpsr)
    upper = s[np.triu_indices(s.shape[0], 1)]
    pairs = len(upper)
    rows.append({"congress": congress, "senators": s.shape[0], "dyads": pairs,
                 "edges": int((np.abs(upper) > config.EDGE_CUTOFF).sum()),
                 "positive_edges": int((upper > config.EDGE_CUTOFF).sum()),
                 "negative_edges": int((upper < -config.EDGE_CUTOFF).sum()),
                 "edge_density": float((np.abs(upper) > config.EDGE_CUTOFF).mean())})
table = pd.DataFrame(rows)
(config.OUTPUT / "in_text").mkdir(parents=True, exist_ok=True)
table.to_csv(config.OUTPUT / "in_text" / "section3_2_2_network_edges.csv", index=False, float_format="%.4f")
print(table.to_string(index=False))
