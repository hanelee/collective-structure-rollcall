"""Figure 2 (Section 3.3.2): Democratic versus Republican Yea share of every roll call, 101st Senate.

Points are shaded by the latent-only MAE of the roll call (roll calls on which each party cast at least 5 votes);
the 20 roll calls with the largest latent-only MAE are circled.

Also writes output/in_text/section3_3_2_worst_bills_by_type.csv: the vote-type composition of the 20 worst
latent-predicted roll calls (all vote types) for the 101st and 114th Senates.

Writes output/figures/figure02_party_vote_splits.pdf and .png.
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from m2pl import failures

if __name__ == "__main__":
    config.ensure_dirs()
    rows = []
    for congress in config.CONGRESSES:
        ranked = failures.ranked_roll_calls(failures.load_inputs(congress))
        worst = ranked.head(failures.N_WORST)
        counts = worst["type"].value_counts()
        for vote_type in failures.VOTE_TYPES:
            rows.append({"senate": congress, "vote_type": vote_type, "among_20_worst": int(counts.get(vote_type, 0))})
        if congress == 101:
            finite = ranked.dem_yea_share.notna() & ranked.rep_yea_share.notna()
            fig, ax = plt.subplots(figsize=(7.2, 6.2))
            scatter = ax.scatter(ranked.dem_yea_share[finite], ranked.rep_yea_share[finite], c=ranked.latent_mae[finite],
                                 cmap="Purples", s=26, linewidths=0, alpha=0.9)
            ax.scatter(worst.dem_yea_share, worst.rep_yea_share, facecolors="none", edgecolors="#1a1a1a", s=80,
                       linewidths=1.2, label=f"worst {len(worst)} bills")
            ax.set_xlabel("Democratic yea share")
            ax.set_ylabel("Republican yea share")
            ax.set_title("S101: party vote splits, shaded by latent-only MAE")
            fig.legend(frameon=False, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.005))
            fig.colorbar(scatter, ax=ax, shrink=0.85).set_label("latent-only mean absolute error")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            fig.savefig(config.FIGURES / "figure02_party_vote_splits.pdf")
            fig.savefig(config.FIGURES / "figure02_party_vote_splits.png", dpi=180)
    table = pd.DataFrame(rows)
    table.to_csv(config.ROOT / "output" / "in_text" / "section3_3_2_worst_bills_by_type.csv", index=False)
    print(table.pivot(index="vote_type", columns="senate", values="among_20_worst").to_string())
