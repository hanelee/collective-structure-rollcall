"""Table 10 (Section 3.5.1): prediction error of positionally moderate senators on party-line votes, 114th Senate.

Same layout and procedure as Table 5 (see table05_party_line_errors_S101.py), for the 114th Senate.

Writes output/tables/table10_party_line_errors.csv and .tex.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from m2pl import failures

if __name__ == "__main__":
    config.ensure_dirs()
    print(f"seed {config.SEEDS['failure_tests']}")
    inputs = failures.load_inputs(114)
    tests = failures.failure_hypothesis_tests(inputs)
    table = tests[tests.test.str.startswith("party-line")].drop(columns="test")
    table.to_csv(config.TABLES / "table10_party_line_errors.csv", index=False)
    (config.TABLES / "table10_party_line_errors.tex").write_text(failures.error_table_tex(table, "Party-line MAE"))
    print(table.round(3).to_string(index=False))
