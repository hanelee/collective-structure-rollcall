"""Tables 7 and 11 and Figures 3 and 4 (Sections 3.4 and 3.5.2): composition of the DC-SBM blocks.

Table 7 (101st Senate, K = 6) and Table 11 (114th Senate, K = 5): for each block, its size, party composition, mean positional
extremity and mean misclassification rate of the latent-only predictor on the 20 worst party-line votes. Blocks are sorted by mean
positional extremity and named B1, B2, ... in that order. Figure 3 and Figure 4: latent loading by DC-SBM block (rows sorted by mean
positional extremity), points coloured by party, the 10 most misclassified senators (ties at the cutoff included) ringed and named.

Reads results/blocks/canonical_partitions_S{c}.csv and results/fits/fit_S{c}.npz.
Writes output/tables/table07_dcsbm_blocks_S101.{csv,tex}, output/tables/table11_dcsbm_blocks_S114.{csv,tex},
output/figures/figure03_latent_loading_by_block_S101.{pdf,png}, output/figures/figure04_latent_loading_by_block_S114.{pdf,png}
and results/blocks/block_senators_S{c}.csv (per-senator block, loading, extremity and misclassification rate).
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from m2pl.block_summaries import block_order, block_table, most_misclassified, senator_table
from m2pl.data import load_fit, load_senate

# Number of blocks K chosen by the lowest mean BIC (Supplement S4, script 02_k_selection_figure.py).
K_BLOCKS = {101: 6, 114: 5}

# Text label of each block, indexed by its position in the extremity order (B1 = lowest mean positional extremity).
# The labels follow the party composition and positional extremity shown in the tables: B1 of the 101st Senate is composed
# predominantly of Southern Democrats; "Moderate" / "Center-right" / "Liberal" / "Conservative" refer to positional extremity
# within the party; the Republicans of the 114th Senate split into Establishment, Center-right and Insurgent blocks.
BLOCK_LABELS = {
    101: {1: "Southern Democrats", 2: "Moderate Republicans", 3: "Moderate Democrats",
          4: "Center-right Republicans", 5: "Liberal Democrats", 6: "Conservative Republicans"},
    114: {1: "Establishment Republicans", 2: "Moderate Democrats", 3: "Center-right Republicans",
          4: "Liberal Democrats", 5: "Insurgent Republicans"},
}
TABLE_NUMBER = {101: 7, 114: 11}
FIGURE_NUMBER = {101: 3, 114: 4}

COLORS = {"D": "#2166ac", "R": "#b2182b", "I": "#7b2d8e"}
# Hand-placed label positions for crowded clusters: surname -> (x in loading units, offset in rows from the block's row).
LABEL_POSITIONS = {
    101: {"CONRAD": (-0.005, 0.42), "EXON": (0.060, 0.42), "HOLLINGS": (0.130, 0.42),
          "SHELBY": (0.020, -0.42), "FORD": (0.085, -0.47), "BREAUX": (0.150, -0.47), "NUNN": (0.215, -0.30),
          "HATFIELD": (0.010, 0.42), "JEFFORDS": (0.095, 0.42), "CHAFEE": (0.165, 0.42)},
    114: {"PAUL": (-0.02, 0.50), "LEE": (0.13, 0.50), "COLLINS": (-0.17, 0.55), "MURKOWSKI": (-0.15, 0.30),
          "AYOTTE": (-0.05, 0.40), "MANCHIN": (-0.19, -0.38), "KIRK": (-0.08, -0.48), "PORTMAN": (0.03, -0.38)},
}


def write_table(c: int, table: pd.DataFrame) -> None:
    stem = config.TABLES / f"table{TABLE_NUMBER[c]:02d}_dcsbm_blocks_S{c}"
    table.drop(columns="dcsbm_block_id").to_csv(stem.with_suffix(".csv"), index=False, float_format="%.3f")
    rows = [f"{r.block} & {r.label} & {r.n} & {r.composition} & "
            f"{r.mean_positional_extremity:.2f} & {r.mean_misclassification_rate:.3f} \\\\" for r in table.itertuples()]
    tex = ("\\begin{tabular}{llrlcc}\n\\toprule\nBlock & Label & $n$ & Composition & Mean extremity & Mean misclass.\\ rate \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    stem.with_suffix(".tex").write_text(tex)
    print(f"Table {TABLE_NUMBER[c]} (S{c}, K = {K_BLOCKS[c]})")
    print(table.drop(columns="dcsbm_block_id").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def draw_figure(c: int, table: pd.DataFrame, labeled: pd.DataFrame) -> None:
    k = K_BLOCKS[c]
    order = block_order(table)
    parties = table.party.to_numpy()
    block = table.block.to_numpy()
    ideology = table.latent_loading.to_numpy()
    rng = np.random.default_rng(config.SEEDS["block_figure_jitter"])
    fig, ax = plt.subplots(figsize=(7.6, 0.62 * k + 1.8))
    pos = {}
    for row, b in enumerate(order):
        members = np.where(block == b)[0]
        jitter = rng.uniform(-0.16, 0.16, size=len(members))
        for party in ("D", "I", "R"):
            sel = parties[members] == party
            if sel.any():
                ax.scatter(ideology[members[sel]], row + jitter[sel], color=COLORS[party], s=42, alpha=0.85, linewidths=0, zorder=2)
        for m, jt in zip(members, jitter):
            pos[m] = (ideology[m], row + jt)
    surnames = [n.split(",")[0].strip().upper() for n in table.name]
    manual = LABEL_POSITIONS[c]
    placed = {}
    for name in labeled.name:
        sn = name.split(",")[0].strip().upper()
        i = surnames.index(sn)
        x, y = pos[i]
        color = COLORS[parties[i]]
        ax.scatter([x], [y], s=330, facecolors="none", edgecolors=color, linewidths=2.0, zorder=3)
        row = round(y)
        n_placed = placed.get(row, 0)
        placed[row] = n_placed + 1
        dy = (0.30, -0.30, 0.46, -0.46)[n_placed % 4]
        lx, ly = manual.get(sn, (x, dy))
        ax.annotate(sn.title(), (x, y), xytext=(lx, row + ly), ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color=color, zorder=4, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=0.8, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=0, shrinkB=6))
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"B{r + 1} (n={int((block == b).sum())})" for r, b in enumerate(order)])
    ax.set_ylim(-0.7, k - 0.3)
    ax.set_xlabel("Latent loading")
    ax.set_ylabel("DC-SBM block")
    ax.set_title(f"S{c}: Latent loadings by DC-SBM block")
    names_long = {"D": "Democrats", "R": "Republicans", "I": "Independents"}
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[p], label=names_long[p])
               for p in ("D", "R", "I") if (parties == p).any()]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.005))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    stem = config.FIGURES / f"figure{FIGURE_NUMBER[c]:02d}_latent_loading_by_block_S{c}"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    plt.close(fig)
    print(f"Figure {FIGURE_NUMBER[c]}: ringed senators {list(labeled.name.str.split(',').str[0].str.title())}")


def main() -> None:
    config.ensure_dirs()
    print("jitter seed", config.SEEDS["block_figure_jitter"])
    for c in config.CONGRESSES:
        senate, fit = load_senate(c), load_fit(c)
        assert np.array_equal(np.asarray(fit["icpsr"]), senate.icpsr), "fit and data list senators in a different order"
        table = senator_table(senate, fit, K_BLOCKS[c])
        table.to_csv(config.RESULTS / "blocks" / f"block_senators_S{c}.csv", index=False)
        write_table(c, block_table(table, BLOCK_LABELS[c]))
        draw_figure(c, table, most_misclassified(table))


if __name__ == "__main__":
    main()
