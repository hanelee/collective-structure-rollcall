"""Figure 1 (Section 3.3.1): positional extremity versus latent-only prediction error on party-line votes, 101st Senate.

Each point is a senator with at least 5 votes among the 20 party-line roll calls with the largest latent-only MAE;
the vertical axis is the senator's mean latent-only MAE on those roll calls. Spearman rank correlation with
SE = sqrt((1 - rho^2) / (n - 2)) is written to output/in_text/section3_3_1_extremity_correlation.csv.

Writes output/figures/figure01_extremity_vs_error.pdf and .png.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from m2pl import failures

PARTY_COLORS = {"D": "#2166ac", "R": "#b2182b", "I": "#7a7a7a"}
PARTY_NAMES = {"D": "Democrats", "R": "Republicans", "I": "Independents"}

if __name__ == "__main__":
    config.ensure_dirs()
    inputs = failures.load_inputs(101)
    parties, extremity = inputs["parties"], inputs["extremity"]
    error = failures.senator_party_line_mae(inputs, failures.worst_party_line_columns(inputs))
    keep = np.isfinite(error)
    rho, _ = spearmanr(extremity[keep], error[keep])
    n = int(keep.sum())
    se = float(np.sqrt((1 - rho ** 2) / (n - 2)))
    p = float(spearmanr(extremity[keep], error[keep])[1])

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for party in ("D", "R", "I"):
        members = (parties == party) & keep
        if members.any():
            ax.scatter(extremity[members], error[members], color=PARTY_COLORS[party], s=34, alpha=0.85,
                       linewidths=0, label=PARTY_NAMES[party])
    ax.set_xlabel("positional extremity")
    ax.set_ylabel("mean latent-only MAE")
    ax.set_title(f"S101: latent-only MAE on the {failures.N_WORST} worst party-line votes (ρ = {rho:.2f})")
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "figure01_extremity_vs_error.pdf")
    fig.savefig(config.FIGURES / "figure01_extremity_vs_error.png", dpi=180)

    result = pd.DataFrame([{"statistic": "Spearman rho (positional extremity, mean party-line MAE)", "value": rho},
                           {"statistic": "standard error sqrt((1 - rho^2) / (n - 2))", "value": se},
                           {"statistic": "p-value", "value": p},
                           {"statistic": "senators (n)", "value": n}])
    result.to_csv(config.ROOT / "output" / "in_text" / "section3_3_1_extremity_correlation.csv", index=False)
    print(result.to_string(index=False))
