"""Table 1 (Section 3.2.1): accuracy and aggregate proportional reduction in error (APRE) of five predictors.

Predictors, evaluated on identical cells (cast votes of senators with DW-NOMINATE scores), for both Senates:
the party baseline (leave-one-out smoothed own-party Yea share), NOMINATE 1D and 2D (per-roll-call logistic
regressions on the fixed DW-NOMINATE ideal points, with bill parameters fitted on the evaluated votes, i.e. in sample),
the latent-only predictor (L with recalibrated intercepts, S = 0) and the full predictor L + S.
The full CSV also holds NOMINATE benchmarks whose bill parameters are estimated without the held-out fifth of the
senators (random folds).

Writes output/tables/table01_predictive_accuracy.{csv,tex}, output/tables/table01_all_models.csv and
output/in_text/section3_2_1_accuracy_gain.csv (gain in accuracy of L + S over latent-only L).
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import expit

import config
from m2pl.data import load_fit, load_senate
from m2pl.prediction import latent_only_probabilities
from m2pl.validation import (evaluation_metrics, leave_one_out_group_probabilities, spatial_predictions)

SEED = config.SEEDS["table01_nominate_folds"]
MODELS = [("party", "Party baseline"), ("nominate1d_in", "NOMINATE 1D"), ("nominate2d_in", "NOMINATE 2D"),
          ("latent_only", "Latent $\\hat{L}$ only"), ("full", "Full $\\hat{L} + \\hat{S}$")]


def evaluate(congress):
    senate, fit = load_senate(congress), load_fit(congress)
    assert np.array_equal(fit["icpsr"], senate.icpsr)
    votes, observed, m, l = senate.votes, senate.observed, fit["m"], fit["l"]
    rng = np.random.default_rng(SEED)
    valid = np.isfinite(senate.nominate_dim1) & np.isfinite(senate.nominate_dim2)
    mask = observed & valid[:, None]
    diagonal = np.diag(m)[:, None]
    predictions = {"party": leave_one_out_group_probabilities(votes, observed, senate.parties),
                   "latent_only": latent_only_probabilities(l, votes, observed),
                   "full": expit(m @ votes - diagonal * votes + diagonal / 2)}
    folds = rng.permutation(np.arange(senate.n_senators) % 5)
    predictions["nominate1d_in"], predictions["nominate1d_cv"] = spatial_predictions(
        senate.nominate_dim1[:, None], votes, mask, folds)
    predictions["nominate2d_in"], predictions["nominate2d_cv"] = spatial_predictions(
        np.column_stack([senate.nominate_dim1, senate.nominate_dim2]), votes, mask, folds)
    return {name: evaluation_metrics(votes, p, mask) for name, p in predictions.items()}


results = {congress: evaluate(congress) for congress in config.CONGRESSES}
print(f"fold seed {SEED}")

long_rows = [{"congress": c, "model": name, **metrics} for c, res in results.items() for name, metrics in res.items()]
config.TABLES.mkdir(parents=True, exist_ok=True)
(config.OUTPUT / "in_text").mkdir(parents=True, exist_ok=True)
pd.DataFrame(long_rows).to_csv(config.TABLES / "table01_all_models.csv", index=False)

rows = []
for key, label in MODELS:
    row = {"model": label.replace("\\hat{", "").replace("$", "").replace("}", "")}
    for c in config.CONGRESSES:
        row[f"S{c}_accuracy_percent"] = 100 * results[c][key]["accuracy"]
        row[f"S{c}_apre"] = results[c][key]["apre"]
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(config.TABLES / "table01_predictive_accuracy.csv", index=False)
print(table.round(3).to_string(index=False))

body = " \\\\\n".join(
    f"    {label} & " + " & ".join(
        f"{100 * results[c][key]['accuracy']:.1f}\\% & {results[c][key]['apre']:.3f}" for c in config.CONGRESSES)
    for key, label in MODELS)
tex = ("\\begin{tabular}{l c c c c} \\toprule\n"
       "    Model & \\multicolumn{2}{c}{S101} & \\multicolumn{2}{c}{S114} \\\\\n"
       "    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n"
       "    & Accuracy & APRE & Accuracy & APRE \\\\ \\midrule\n"
       f"{body} \\\\ \\bottomrule\n\\end{{tabular}}\n")
(config.TABLES / "table01_predictive_accuracy.tex").write_text(tex)

gain = pd.DataFrame([{"congress": c, "statistic": "accuracy_gain_full_over_latent_only_percentage_points",
                      "value": 100 * (results[c]["full"]["accuracy"] - results[c]["latent_only"]["accuracy"])}
                     for c in config.CONGRESSES])
gain.to_csv(config.OUTPUT / "in_text" / "section3_2_1_accuracy_gain.csv", index=False)
print(gain.round(2).to_string(index=False))
