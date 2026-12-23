"""Tables 2 and 3 (Section 3.2.1): validation of the latent factors of the 101st Senate.

Table 2: correlation between the DW-NOMINATE scores (dimensions 1 and 2) and the two varimax factor loadings
(A_1, A_2) of the fitted latent component L.
Table 3: correlation between the bill factors theta = A^T Y and the Democratic and Republican Yea shares
(p_D, p_R) of each roll call (cast votes only).

The sign of a factor is not identified. A_2, and with it theta_2, is oriented so that corr(NOMINATE dimension 1, A_2) > 0.
Writes output/tables/table02_nominate_loadings.{csv,tex} and output/tables/table03_bill_factors_party_shares.{csv,tex}.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl.data import load_fit, load_senate
from m2pl.latent_factors import bill_factors, correlation_matrix, factor_loadings, party_yea_shares
from m2pl.validation import signed

senate, fit = load_senate(101), load_fit(101)
assert np.array_equal(fit["icpsr"], senate.icpsr)
a = factor_loadings(fit["l"])
assert a.shape[1] == 2, "L has rank two"
nominate = [senate.nominate_dim1, senate.nominate_dim2]

if np.corrcoef(senate.nominate_dim1, a[:, 1])[0, 1] < 0:
    a[:, 1] *= -1
table2 = correlation_matrix(nominate, [a[:, 0], a[:, 1]])
theta = bill_factors(a, senate.votes)
p_d, p_r = party_yea_shares(senate.votes, senate.observed, senate.parties)
table3 = correlation_matrix([theta[0], theta[1]], [p_d, p_r])

config.TABLES.mkdir(parents=True, exist_ok=True)
pd.DataFrame(table2, index=["NOM dim 1", "NOM dim 2"], columns=["A1", "A2"]).rename_axis("row").to_csv(
    config.TABLES / "table02_nominate_loadings.csv", float_format="%.4f")
pd.DataFrame(table3, index=["theta1", "theta2"], columns=["p_D", "p_R"]).rename_axis("row").to_csv(
    config.TABLES / "table03_bill_factors_party_shares.csv", float_format="%.4f")
(config.TABLES / "table02_nominate_loadings.tex").write_text(
    "\\begin{tabular}{c c c} \\toprule\n     & $\\hat{A}_{1}$ & $\\hat{A}_{2}$ \\\\ \\midrule\n"
    f"    NOM dim 1 & {signed(table2[0, 0])} & {signed(table2[0, 1])} \\\\\n"
    f"    NOM dim 2 & {signed(table2[1, 0])} & {signed(table2[1, 1])} \\\\ \\bottomrule\n\\end{{tabular}}\n")
(config.TABLES / "table03_bill_factors_party_shares.tex").write_text(
    "\\begin{tabular}{c c c} \\toprule\n     & $p_{\\text{D}}$ & $p_{\\text{R}}$ \\\\ \\midrule\n"
    f"    $\\hat{{\\boldsymbol{{\\theta}}}}_{{1}}$ & {signed(table3[0, 0])} & {signed(table3[0, 1])} \\\\\n"
    f"    $\\hat{{\\boldsymbol{{\\theta}}}}_{{2}}$ & {signed(table3[1, 0])} & {signed(table3[1, 1])} \\\\ \\bottomrule\n\\end{{tabular}}\n")
print("Table 2 (rows NOMINATE dim 1, 2; columns A1, A2):\n", np.round(table2, 3))
print("Table 3 (rows theta1, theta2; columns p_D, p_R):\n", np.round(table3, 3))
