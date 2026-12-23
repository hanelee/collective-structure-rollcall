"""Table 5 (Section 3.3.1): prediction error of positionally moderate senators on party-line votes, 101st Senate.

Mean absolute error (MAE) of the latent-only predictor and of the full model for the bottom third of senators by
positional extremity, on party-line roll calls versus all other roll calls (roll-call MAEs weighted by the number
of votes cast by moderates), with a permutation p-value (10,000 shuffles of the vote-type labels across roll calls).

Writes output/tables/table05_party_line_errors.csv and .tex.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from m2pl import failures

if __name__ == "__main__":
    config.ensure_dirs()
    print(f"seed {config.SEEDS['failure_tests']}")
    inputs = failures.load_inputs(101)
    tests = failures.failure_hypothesis_tests(inputs)
    table = tests[tests.test.str.startswith("party-line")].drop(columns="test")
    table.to_csv(config.TABLES / "table05_party_line_errors.csv", index=False)
    (config.TABLES / "table05_party_line_errors.tex").write_text(failures.error_table_tex(table, "Party-line MAE"))
    print(table.round(3).to_string(index=False))
