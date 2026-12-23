"""Table 9 (Section 3.5.1): correlation of the bill factors theta = A^T Y with the Democratic and Republican Yea
shares (p_D, p_R), for the 101st and 114th Senates.

The factors are the varimax loadings of the fitted latent component L (rank two in both Senates). The sign of a factor
is not identified. A_1 is oriented so that corr(NOMINATE dimension 1, A_1) > 0 in both Senates. For the 101st Senate A_2 is
oriented as in Table 3 (corr(NOMINATE dimension 1, A_2) > 0); for the 114th Senate A_2 keeps the sign returned by the varimax
routine.
Writes output/tables/table09_latent_factors_two_senates.{csv,tex}.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl.data import load_fit, load_senate
from m2pl.latent_factors import bill_factors, correlation_matrix, factor_loadings, party_yea_shares
from m2pl.validation import signed

blocks = {}
for congress in config.CONGRESSES:
    senate, fit = load_senate(congress), load_fit(congress)
    assert np.array_equal(fit["icpsr"], senate.icpsr)
    a = factor_loadings(fit["l"])
    assert a.shape[1] == 2, "L has rank two"
    if np.corrcoef(senate.nominate_dim1, a[:, 0])[0, 1] < 0:
        a[:, 0] *= -1
    if congress == 101 and np.corrcoef(senate.nominate_dim1, a[:, 1])[0, 1] < 0:
        a[:, 1] *= -1
    theta = bill_factors(a, senate.votes)
    p_d, p_r = party_yea_shares(senate.votes, senate.observed, senate.parties)
    blocks[congress] = correlation_matrix([theta[0], theta[1]], [p_d, p_r])

rows = [{"factor": f"theta{k + 1}", **{f"S{c}_{share}": blocks[c][k, j] for c in config.CONGRESSES
                                         for j, share in enumerate(("p_D", "p_R"))}} for k in range(2)]
table = pd.DataFrame(rows)
config.TABLES.mkdir(parents=True, exist_ok=True)
table.to_csv(config.TABLES / "table09_latent_factors_two_senates.csv", index=False, float_format="%.4f")
body = " \\\\\n".join(
    f"    $\\hat{{\\boldsymbol{{\\theta}}}}_{{{k + 1}}}$ & " + " & ".join(
        signed(blocks[c][k, j]) for c in config.CONGRESSES for j in range(2)) for k in range(2))
(config.TABLES / "table09_latent_factors_two_senates.tex").write_text(
    "\\begin{tabular}{l c c c c} \\toprule\n    & \\multicolumn{2}{c}{S101} & \\multicolumn{2}{c}{S114} \\\\\n"
    "    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n"
    "    & $p_{\\text{D}}$ & $p_{\\text{R}}$ & $p_{\\text{D}}$ & $p_{\\text{R}}$ \\\\ \\midrule\n"
    f"{body} \\\\ \\bottomrule\n\\end{{tabular}}\n")
print(table.round(3).to_string(index=False))
