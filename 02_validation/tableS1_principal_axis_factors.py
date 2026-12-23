"""Supplement S2, Table S1: principal-axis bill factors of the 101st Senate versus party split and chamber Yea share.

The principal axes of L are its two leading eigenvectors scaled by the square roots of the eigenvalues; theta_pr = A_pr^T Y.
Table S1 reports Spearman correlations of |theta_pr,k - mean(theta_pr,k)| with the party split |p_D - p_R| and of
theta_pr,k with the chamber Yea share (cast votes only). The sign of a principal axis is not identified: theta_pr,1 is
oriented to correlate negatively and theta_pr,2 positively with the chamber Yea share. The same statistics for the
varimax factors are written to the full CSV.
Writes output/tables/tableS1_principal_axis_factors.{csv,tex} and output/tables/tableS1_all_bases.csv.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from m2pl.data import load_fit, load_senate
from m2pl.latent_factors import bill_factors, factor_loadings, party_yea_shares, principal_axis_loadings
from m2pl.prediction import column_mean_where
from m2pl.validation import signed

senate, fit = load_senate(101), load_fit(101)
assert np.array_equal(fit["icpsr"], senate.icpsr)
votes, observed = senate.votes, senate.observed
p_d, p_r = party_yea_shares(votes, observed, senate.parties)
party_split = np.abs(p_d - p_r)
yea_share = column_mean_where(votes, observed)

rows = []
for basis, loadings in (("varimax", factor_loadings(fit["l"])), ("principal axis", principal_axis_loadings(fit["l"]))):
    theta = bill_factors(loadings, votes)
    for k in range(2):
        rho_split, p_split = spearmanr(np.abs(theta[k] - theta[k].mean()), party_split)
        rho_yea, p_yea = spearmanr(theta[k], yea_share)
        if basis == "principal axis" and (rho_yea > 0) == (k == 0):
            rho_yea = -rho_yea
        rows.append({"basis": basis, "factor": k + 1, "spearman_abs_deviation_vs_party_split": float(rho_split),
                     "p_party_split": float(p_split), "spearman_vs_yea_share": float(rho_yea), "p_yea_share": float(p_yea)})
full = pd.DataFrame(rows)
config.TABLES.mkdir(parents=True, exist_ok=True)
full.to_csv(config.TABLES / "tableS1_all_bases.csv", index=False)
principal = full[full.basis == "principal axis"].set_index("factor")
table = principal[["spearman_abs_deviation_vs_party_split", "spearman_vs_yea_share"]].rename(
    columns={"spearman_abs_deviation_vs_party_split": "rho_party_split", "spearman_vs_yea_share": "rho_yea_share"})
table.index = [f"theta_pr{k}" for k in table.index]
table.rename_axis("factor").to_csv(config.TABLES / "tableS1_principal_axis_factors.csv", float_format="%.4f")
v = table.to_numpy()
(config.TABLES / "tableS1_principal_axis_factors.tex").write_text(
    "\\begin{tabular}{c c c} \\toprule\n     & $\\rho(\\cdot, \\text{party split})$ &  $\\rho(\\cdot, \\text{yea share})$ \\\\ \\midrule\n"
    f"    $\\hat{{\\boldsymbol{{\\theta}}}}_{{\\text{{pr}}, 1}}$ & {signed(v[0, 0])} & {signed(v[0, 1])} \\\\\n"
    f"    $\\hat{{\\boldsymbol{{\\theta}}}}_{{\\text{{pr}}, 2}}$ & {signed(v[1, 0])} & {signed(v[1, 1])} \\\\ \\bottomrule\n\\end{{tabular}}\n")
print(full.round(4).to_string(index=False))
