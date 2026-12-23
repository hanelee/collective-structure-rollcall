"""Table 4 and the effective-rank comparison (Section 3.2.2): can observable networks explain the fitted network S?

One OLS regression of the S edge weight on five observable networks of the 101st Senate -- shared committee memberships
(committee plus subcommittee), cosponsorship, geographic neighbor, religion and veteran status -- over the 4,851 senator
dyads, with dyadic-robust standard errors (Fafchamps and Gubert 2007; p-values from a t distribution with 98 degrees of
freedom). The geographic neighbor network is 12 minus the shortest-path distance between the senators' states on the
state adjacency graph (12 for states that are not connected), so that senators from the same state score 12.
The effective rank of S and of each network is also reported.
Writes output/tables/table04_network_regression.{csv,tex} and output/in_text/section3_2_2_effective_rank.csv.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl.data import load_external_networks, load_fit, load_senate, state_adjacency_distances
from m2pl.validation import dyadic_robust_regression, effective_rank, signed

senate, fit = load_senate(101), load_fit(101)
networks = load_external_networks()
assert np.array_equal(fit["icpsr"], senate.icpsr) and np.array_equal(networks["icpsr"], senate.icpsr)
s = fit["s"]
n = s.shape[0]

distance = state_adjacency_distances(senate.states)
neighbor = 12 - np.where(np.isnan(distance), 12, distance)
covariates = {"committee": networks["committee"] + networks["subcommittee"], "cosponsor": networks["cosponsorship"],
              "neighbor": neighbor, "religion": networks["religion"], "veteran": networks["veteran"]}
rows, cols = np.triu_indices(n, k=1)
x = np.column_stack([covariates[name][rows, cols] for name in covariates])
result = dyadic_robust_regression(s[rows, cols], x, n, rows, cols)
print(f"senators {n}, dyads {len(rows)}, R2 = {result['r2']:.4f}, dyadic degrees of freedom {n - 1}")

labels = {"intercept": "Intercept", "committee": "Committee", "cosponsor": "Cosponsorship",
          "neighbor": "Geographic neighbor", "religion": "Religion", "veteran": "Veteran"}
table = pd.DataFrame({"predictor": list(labels.values()), "beta": result["beta"], "dyadic_se": result["se_dyadic"],
                      "p_value": result["p_dyadic"], "r2": result["r2"], "dyads": len(rows), "dyadic_df": n - 1})
config.TABLES.mkdir(parents=True, exist_ok=True)
table.to_csv(config.TABLES / "table04_network_regression.csv", index=False)
print(table.to_string(index=False))

def p_text(p):
    if p >= 0.01:
        return f"${p:.3f}$"
    if p >= 0.001:
        return f"${p:.4f}$".rstrip("0")
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"${float(mantissa):.1f} \\times 10^{{{int(exponent)}}}$"


def stars(p):
    return "\\,***" if p < 0.001 else "\\,**" if p < 0.01 else "\\,*" if p < 0.05 else ""


body = [f"    {r.predictor} & {signed(r.beta, 4)} & ${r.dyadic_se:.4f}$ & {p_text(r.p_value)}{stars(r.p_value)} \\\\"
        for r in table.itertuples()]
(config.TABLES / "table04_network_regression.tex").write_text(
    "\\begin{tabular}{l c c c} \\toprule\n    Predictor & $\\hat{\\beta}$ & Dyadic SE & $p$-value \\\\ \\midrule\n"
    + "\n".join(body[:-1]) + "\n" + body[-1] + " \\midrule\n"
    f"    \\multicolumn{{4}}{{l}}{{$R^2 = {result['r2']:.3f}$, $^{{*}}p < 0.05$, $^{{**}}p < 0.01$, $^{{***}}p < 0.001$}} \\\\ \\bottomrule\n"
    "\\end{tabular}\n")


def symmetrized(matrix):
    out = (matrix + matrix.T) / 2
    np.fill_diagonal(out, 0)
    return out

ranks = {"S": effective_rank(s)}
ranks.update({name: effective_rank(symmetrized(m)) for name, m in covariates.items()})
(config.OUTPUT / "in_text").mkdir(parents=True, exist_ok=True)
pd.DataFrame({"network": list(ranks), "effective_rank": list(ranks.values())}).to_csv(
    config.OUTPUT / "in_text" / "section3_2_2_effective_rank.csv", index=False, float_format="%.2f")
print("effective rank: " + ", ".join(f"{k} {v:.1f}" for k, v in ranks.items()))
