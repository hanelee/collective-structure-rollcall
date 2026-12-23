"""Figure S1 and the statistics of Supplement S4: choice of the number of blocks K.

Reads results/blocks/dcsbm_summary_S{101,114}.csv (script 01_fit_dcsbm.py). Writes
  output/figures/figureS1_dcsbm_bic_by_K.{pdf,png}   mean BIC against K (bars = one standard deviation over the 10 searches),
                                                      the minimum circled, both Senates
  output/in_text/sectionS4_dcsbm_selection.csv       mean BIC by K, the selected K, the number of distinct partitions among the
                                                      10 searches and the mean and maximum pairwise disagreement (senators)
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

BLUE, GRID, INK = "#2a76d9", "#e3e2de", "#4a4a48"
SENATE_SIZE = {101: 99, 114: 100}
# (congress, K) pairs whose search-to-search disagreement is quoted in Supplement S4, with the values printed in the paper
QUOTED = {(101, 6): {"distinct_partitions": 8, "disagree_mean": 13.2, "disagree_max": 29},
          (114, 5): {"distinct_partitions": 9, "disagree_mean": 6.7, "disagree_max": 14},
          (114, 6): {"disagree_mean": 14.4, "disagree_max": 26}}


def main() -> None:
    config.ensure_dirs()
    (config.OUTPUT / "in_text").mkdir(parents=True, exist_ok=True)
    summaries = {c: pd.read_csv(config.RESULTS / "blocks" / f"dcsbm_summary_S{c}.csv").sort_values("K") for c in config.CONGRESSES}

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), facecolor="white")
    rows = []
    for ax, c in zip(axes, config.CONGRESSES):
        s = summaries[c]
        k_chosen = int(s.loc[s.bic_mean.idxmin(), "K"])
        best = s[s.K == k_chosen].iloc[0]
        ax.errorbar(s.K, s.bic_mean, yerr=s.bic_sd, color=BLUE, lw=2.2, marker="o", ms=6, capsize=3, zorder=3)
        ax.scatter([k_chosen], [best.bic_mean], s=330, facecolors="none", edgecolors="black", linewidths=1.4, zorder=4)
        ax.annotate(f"BIC minimum, K = {k_chosen}", (k_chosen, best.bic_mean), xytext=(14, -2), textcoords="offset points",
                    va="center", fontsize=9, color="black")
        ax.set_title(f"{c}st Senate" if c == 101 else f"{c}th Senate", loc="left", fontsize=11)
        ax.set_xlabel("Number of blocks K", color=INK)
        ax.set_ylabel("BIC", color=INK)
        ax.set_xticks(range(2, 11))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cfcec9")

        rows.append({"congress": c, "K": k_chosen, "statistic": "selected K (lowest mean BIC)", "value": k_chosen, "paper_value": {101: 6, 114: 5}[c]})
        for _, r in s.iterrows():
            k = int(r.K)
            rows.append({"congress": c, "K": k, "statistic": "mean BIC over 10 searches", "value": round(r.bic_mean, 1),
                         "paper_value": {(114, 5): 5600.0, (114, 6): 5600.3}.get((c, k))})
            rows.append({"congress": c, "K": k, "statistic": "standard deviation of BIC", "value": round(r.bic_sd, 1), "paper_value": None})
            for stat, label in (("distinct_partitions", "distinct partitions among the 10 searches"),
                                ("disagree_mean", "mean pairwise disagreement between searches (senators)"),
                                ("disagree_max", "maximum pairwise disagreement between searches (senators)")):
                value = r[stat] if stat == "distinct_partitions" else round(r[stat], 1)
                rows.append({"congress": c, "K": k, "statistic": label, "value": value,
                             "paper_value": QUOTED.get((c, k), {}).get(stat)})
        rows.append({"congress": c, "K": None, "statistic": "number of senators", "value": SENATE_SIZE[c], "paper_value": SENATE_SIZE[c]})
    fig.tight_layout()
    stem = config.FIGURES / "figureS1_dcsbm_bic_by_K"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT / "in_text" / "sectionS4_dcsbm_selection.csv", index=False)
    print(out[out.paper_value.notna()].to_string(index=False))
    print("wrote", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
