"""Table 6 (Section 3.3.2): prediction error on intra-party split votes versus all other votes, all senators.

MAE of the latent-only predictor and of the full model on intra-party split roll calls versus all other roll calls
(roll-call MAEs weighted by the number of votes cast), with a permutation p-value (10,000 shuffles of the vote-type
labels). The paper's Table 6 is the 101st Senate; the 114th Senate rows are written to the CSV as well.

Writes output/tables/table06_intra_party_errors.csv (columns senate, model, ...) and
output/tables/table06_intra_party_errors.tex (101st Senate only, as in the paper).
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from m2pl import failures

if __name__ == "__main__":
    config.ensure_dirs()
    print(f"seed {config.SEEDS['failure_tests']}")
    frames = []
    for congress in config.CONGRESSES:
        tests = failures.failure_hypothesis_tests(failures.load_inputs(congress))
        part = tests[tests.test == "intra-party split"].drop(columns="test")
        frames.append(part.assign(senate=congress))
    table = pd.concat(frames)[["senate", "model", "mae_target", "mae_other", "gap", "permutation_p"]]
    table.to_csv(config.TABLES / "table06_intra_party_errors.csv", index=False)
    paper = table[table.senate == 101]
    (config.TABLES / "table06_intra_party_errors.tex").write_text(failures.error_table_tex(paper, "Intra-party MAE"))
    print(table.round(3).to_string(index=False))
