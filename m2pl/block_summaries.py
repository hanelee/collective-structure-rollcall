"""Block composition, positional extremity and misclassification summaries for the DC-SBM blocks (Sections 3.4 and 3.5.2).

Misclassification: the latent-only predictor (L alone, senator-specific recalibrated intercepts) is scored on the 20 party-line roll
calls with the highest latent-only mean absolute error (party-line roll calls with at least 5 Yea/Nay votes from each party). A senator's
misclassification rate is the share of his or her votes on those roll calls that the predictor gets wrong (senators with at least
5 such votes).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from m2pl.admm import factor_loadings
from m2pl.prediction import (classify_vote, extremity_percentile, ideology_factor, latent_only_probabilities,
                             column_mean_where)

N_WORST = 20
MIN_PARTY_VOTES = 5
TOP_N = 10


def load_blocks(senate, k: int) -> np.ndarray:
    """Canonical DC-SBM block of every senator for K blocks, in the row order of ``senate.icpsr``."""
    part = pd.read_csv(config.RESULTS / "blocks" / f"canonical_partitions_S{senate.congress}.csv")
    part = part[part.K == k].set_index("icpsr")["block"]
    assert len(part) == senate.n_senators, "partition does not cover every senator"
    return part.loc[senate.icpsr].to_numpy().astype(int)


def positional_extremity(senate, fit):
    """Latent loading on the ideology factor (Republicans positive) and positional extremity percentile of every senator."""
    ideology, _ = ideology_factor(factor_loadings(fit["l"]), senate.parties)
    return ideology, extremity_percentile(ideology, senate.parties)


def worst_party_line_votes(senate, fit, n_worst: int = N_WORST) -> tuple:
    """Columns of the ``n_worst`` party-line roll calls with the highest latent-only mean absolute error, and the latent-only probabilities."""
    y, observed, parties = senate.votes, senate.observed, senate.parties
    p = latent_only_probabilities(fit["l"], y, observed)
    share = column_mean_where(y, observed)
    dem = column_mean_where(y, (parties == "D")[:, None] & observed)
    rep = column_mean_where(y, (parties == "R")[:, None] & observed)
    dem_n = ((parties == "D")[:, None] & observed).sum(0)
    rep_n = ((parties == "R")[:, None] & observed).sum(0)
    mae = column_mean_where(np.abs(y - p), observed)
    eligible = [n for n in range(y.shape[1])
                if observed[:, n].sum() >= 2 * MIN_PARTY_VOTES and dem_n[n] >= MIN_PARTY_VOTES and rep_n[n] >= MIN_PARTY_VOTES
                and classify_vote(min(share[n], 1 - share[n]), dem[n], rep[n]) == "party-line"]
    return np.array(sorted(eligible, key=lambda n: -mae[n])[:n_worst]), p


def misclassification_rates(senate, fit) -> np.ndarray:
    """Share of each senator's votes on the 20 worst party-line roll calls misclassified by the latent-only predictor (NaN if < 5 votes)."""
    worst, p = worst_party_line_votes(senate, fit)
    votes = senate.observed[:, worst]
    wrong = votes & ((p[:, worst] >= 0.5) != senate.votes[:, worst].astype(bool))
    n_votes = votes.sum(axis=1)
    return np.where(n_votes >= 5, wrong.sum(axis=1) / np.maximum(n_votes, 1), np.nan)


def senator_table(senate, fit, k: int) -> pd.DataFrame:
    """One row per senator: name, party, state, block, latent loading, positional extremity and misclassification rate."""
    ideology, extremity = positional_extremity(senate, fit)
    return pd.DataFrame({
        "icpsr": senate.icpsr, "name": senate.names, "party": senate.parties, "state": senate.states,
        "block": load_blocks(senate, k), "latent_loading": ideology, "positional_extremity": extremity,
        "misclassification_rate": misclassification_rates(senate, fit)})


def block_order(table: pd.DataFrame) -> list:
    """Block ids sorted by mean positional extremity (B1 = lowest)."""
    return list(table.groupby("block")["positional_extremity"].mean().sort_values().index)


def composition_string(parties) -> str:
    """Party composition such as '16D / 0R' or '23D / 1I / 0R' (Independents listed only if present)."""
    parts = [f"{int((parties == 'D').sum())}D"]
    if (parties == "I").any():
        parts.append(f"{int((parties == 'I').sum())}I")
    parts.append(f"{int((parties == 'R').sum())}R")
    return " / ".join(parts)


def block_table(table: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """Table 7 / Table 11 rows. ``labels`` maps the position of a block in the extremity order (1 = B1) to its text label."""
    rows = []
    for rank, b in enumerate(block_order(table), start=1):
        g = table[table.block == b]
        rows.append({"block": f"B{rank}", "dcsbm_block_id": int(b), "label": labels[rank], "n": len(g),
                     "composition": composition_string(g.party.to_numpy()),
                     "mean_positional_extremity": g.positional_extremity.mean(),
                     "mean_misclassification_rate": g.misclassification_rate.mean()})
    return pd.DataFrame(rows)


def most_misclassified(table: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """The ``n`` senators with the highest misclassification rate; ties at the cutoff are all kept."""
    ranked = table.dropna(subset=["misclassification_rate"]).sort_values("misclassification_rate", ascending=False)
    cutoff = ranked["misclassification_rate"].iloc[n - 1]
    return ranked[ranked["misclassification_rate"] >= cutoff - 1e-12]
