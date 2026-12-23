"""Failures of the latent factor model (Sections 3.3 and 3.5.1).

Definitions used throughout (Section 3.3)
-----------------------------------------
* Latent-only prediction: the predicted Yea probability that keeps the latent component L and sets the fitted
  network S to zero, with each senator's intercept re-estimated by logistic regression on cast votes with L held
  fixed (``m2pl.prediction.latent_only_probabilities``). The full-model prediction is the conditional probability
  implied by M = L + S (equation 3).
* Prediction error of a roll call: the mean absolute error (MAE) |y - p| over the senators who cast a vote.
* Vote types (``m2pl.prediction.classify_vote``), from the chamber's minority share and each party's Yea share:
  consensus (chamber minority below 15%); intra-party split (at least one party has an internal minority of
  25% or more); party-line (the parties' Yea shares differ by at least 50 points and each party's internal
  minority is at most 15%); mixed (everything else). A vote is tested for "consensus" first, then for "intra-party
  split", then for "party-line".
* Positional extremity: distance of a senator's position on the ideology factor (the column of A most aligned with
  party) from the between-party midpoint, rank-transformed to [0, 1]. Positionally moderate senators are the bottom
  third (extremity <= 1/3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

import config
from m2pl.admm import conditional_probabilities, factor_loadings
from m2pl.data import load_fit, load_senate
from m2pl.prediction import (classify_vote, extremity_percentile, ideology_factor, latent_only_probabilities,
                             column_mean_where)

VOTE_TYPES = ("party-line", "consensus", "intra-party split", "mixed")
MIN_PARTY_VOTES = 5          # a roll call is ranked only if each party has at least this many votes cast
N_WORST = 20                 # number of worst-predicted roll calls used in Figures 1-2 and Tables 7 and 11
MODERATE_CUTOFF = 1 / 3      # positionally moderate senators: bottom third of positional extremity


def load_inputs(congress: int) -> dict:
    """Votes, fitted matrices, predictions and per-roll-call quantities for one Senate."""
    senate = load_senate(congress)
    fit = load_fit(congress)
    assert np.array_equal(fit["icpsr"], senate.icpsr), "fit and vote matrix senator orders differ"
    y, observed, parties = senate.votes, senate.observed, senate.parties
    p_latent = latent_only_probabilities(fit["l"], y, observed)
    p_full = conditional_probabilities(fit["m"], y)
    ideology, _ = ideology_factor(factor_loadings(fit["l"]), parties)
    extremity = extremity_percentile(ideology, parties)
    dem_obs = (parties == "D")[:, None] & observed
    rep_obs = (parties == "R")[:, None] & observed
    chamber = column_mean_where(y, observed)
    shares = {"dem": column_mean_where(y, dem_obs), "rep": column_mean_where(y, rep_obs), "chamber": chamber}
    types = np.array([classify_vote(min(chamber[n], 1 - chamber[n]), shares["dem"][n], shares["rep"][n])
                      for n in range(y.shape[1])])
    return {"senate": senate, "fit": fit, "y": y, "observed": observed, "parties": parties,
            "p_latent": p_latent, "p_full": p_full, "ideology": ideology, "extremity": extremity,
            "shares": shares, "types": types,
            "dem_votes": dem_obs.sum(axis=0), "rep_votes": rep_obs.sum(axis=0)}


def roll_call_table(inputs: dict) -> pd.DataFrame:
    """One row per roll call: type, party Yea shares, latent-only and full-model MAE, and eligibility for ranking."""
    senate, y, observed = inputs["senate"], inputs["y"], inputs["observed"]
    rows = pd.DataFrame({
        "column": np.arange(y.shape[1]),
        "rollnumber": senate.rollnumbers,
        "date": [r["date"] for r in senate.rollcalls],
        "bill_number": [r["bill_number"] for r in senate.rollcalls],
        "vote_desc": [r["vote_desc"] for r in senate.rollcalls],
        "votes_cast": observed.sum(axis=0),
        "dem_yea_share": inputs["shares"]["dem"],
        "rep_yea_share": inputs["shares"]["rep"],
        "type": inputs["types"],
        "latent_mae": column_mean_where(np.abs(y - inputs["p_latent"]), observed),
        "full_mae": column_mean_where(np.abs(y - inputs["p_full"]), observed),
    })
    rows["eligible"] = ((rows.votes_cast >= 2 * MIN_PARTY_VOTES) & (inputs["dem_votes"] >= MIN_PARTY_VOTES)
                        & (inputs["rep_votes"] >= MIN_PARTY_VOTES))
    return rows


def ranked_roll_calls(inputs: dict) -> pd.DataFrame:
    """Eligible roll calls sorted from the largest to the smallest latent-only MAE."""
    table = roll_call_table(inputs)
    order = np.argsort(-table["latent_mae"].to_numpy())
    table = table.iloc[order]
    table = table[table.eligible].reset_index(drop=True)
    table.insert(0, "latent_mae_rank", np.arange(1, len(table) + 1))
    return table


def worst_party_line_columns(inputs: dict, n_worst: int = N_WORST) -> np.ndarray:
    """Columns of the ``n_worst`` party-line roll calls with the largest latent-only MAE."""
    ranked = ranked_roll_calls(inputs)
    return ranked[ranked["type"] == "party-line"]["column"].to_numpy()[:n_worst]


def senator_party_line_mae(inputs: dict, columns: np.ndarray, min_votes: int = 5) -> np.ndarray:
    """Mean latent-only MAE of each senator on ``columns`` (NaN for senators with fewer than ``min_votes`` votes)."""
    cast = inputs["observed"][:, columns]
    error = np.abs(inputs["y"] - inputs["p_latent"])[:, columns]
    n = cast.sum(axis=1)
    return np.where(n >= min_votes, (error * cast).sum(axis=1) / np.maximum(n, 1), np.nan)


def senator_misclassification_rate(inputs: dict, columns: np.ndarray, min_votes: int = 5) -> np.ndarray:
    """Share of each senator's votes on ``columns`` that the latent-only predictor gets wrong.

    A vote is wrong when the predicted Yea probability is on the other side of 0.5 from the vote. Senators with
    fewer than ``min_votes`` cast votes on ``columns`` get NaN.
    """
    cast = inputs["observed"][:, columns]
    wrong = cast & ((inputs["p_latent"][:, columns] >= 0.5) != inputs["y"][:, columns])
    n = cast.sum(axis=1)
    return np.where(n >= min_votes, wrong.sum(axis=1) / np.maximum(n, 1), np.nan)


def weighted_gap_permutation(per_roll, weights, mask, rng, draws=10000):
    """Weighted mean of ``per_roll`` on ``mask`` roll calls minus on the others, with a two-sided permutation p.

    ``weights`` are the numbers of votes behind each roll-call mean. The vote-type labels ``mask`` are permuted
    across roll calls ``draws`` times (one ``rng.permutation`` call per draw).
    """
    def gap(labels):
        return float(np.average(per_roll[labels], weights=weights[labels])
                     - np.average(per_roll[~labels], weights=weights[~labels]))

    observed_gap = gap(mask)
    null = np.empty(draws)
    for b in range(draws):
        null[b] = gap(rng.permutation(mask))
    return observed_gap, float((1 + np.sum(np.abs(null) >= abs(observed_gap))) / (draws + 1))


def failure_hypothesis_tests(inputs: dict, seed: int = config.SEEDS["failure_tests"], draws: int = 10000) -> pd.DataFrame:
    """Prediction-error gaps behind Tables 5, 6 and 10.

    ``intra-party split``: all senators, intra-party split roll calls against all other roll calls (Table 6).
    ``party-line``: positionally moderate senators only, party-line roll calls against all other roll calls
    (Tables 5 and 10). Each is computed for the latent-only predictor and the full model; roll-call MAEs are
    averaged with the number of votes as weights. The p-values permute the vote-type labels.
    The random draws are made in the order: split/latent, split/full, party-line/latent, party-line/full.
    """
    y, observed = inputs["y"], inputs["observed"]
    absolute = {"latent": np.abs(y - inputs["p_latent"]), "full": np.abs(y - inputs["p_full"])}
    rng = np.random.default_rng(seed)
    types = inputs["types"]
    counts = observed.sum(axis=0).astype(float)
    split = types == "intra-party split"
    party_line = types == "party-line"
    moderates = inputs["extremity"] <= MODERATE_CUTOFF
    moderate_obs = observed & moderates[:, None]
    moderate_counts = moderate_obs.sum(axis=0).astype(float)
    keep = moderate_counts > 0
    rows = []
    for model, label in (("latent", "Latent only"), ("full", "Full L+S")):
        per_roll = column_mean_where(absolute[model], observed)
        gap, p = weighted_gap_permutation(per_roll, counts, split, rng, draws)
        rows.append({"test": "intra-party split", "model": label,
                     "mae_target": float(np.average(per_roll[split], weights=counts[split])),
                     "mae_other": float(np.average(per_roll[~split], weights=counts[~split])),
                     "gap": gap, "permutation_p": p})
    for model, label in (("latent", "Latent only"), ("full", "Full L+S")):
        per_roll = column_mean_where(np.where(moderates[:, None], absolute[model], 0.0), moderate_obs)
        gap, p = weighted_gap_permutation(per_roll[keep], moderate_counts[keep], party_line[keep], rng, draws)
        rows.append({"test": "party-line (positionally moderate senators)", "model": label,
                     "mae_target": float(np.average(per_roll[keep & party_line],
                                                    weights=moderate_counts[keep & party_line])),
                     "mae_other": float(np.average(per_roll[keep & ~party_line],
                                                   weights=moderate_counts[keep & ~party_line])),
                     "gap": gap, "permutation_p": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ co-defection tests (Section 3.3.2)

def defector_edge_strength_test(inputs: dict, rng, draws: int = 5000) -> dict:
    """Are defectors more strongly connected to each other in S than to loyalists? (Section 3.3.2, test i)

    For every intra-party split roll call and party with at least 4 votes cast, the party's defectors are the
    senators whose vote differs from the party's majority vote (a Yea share of 0.5 or more counts as a Yea majority)
    and the loyalists are the others. A unit (roll call x party) is used when it has at least 2 defectors and 1
    loyalist. The edge-strength ratio of a unit is the mean S weight over defector-defector pairs divided by the mean
    S weight over defector-loyalist pairs (units with a zero denominator are dropped). The test statistic is the mean
    ratio over units; the null redraws, in every unit, which same-party senators are defectors (same number of
    defectors) and the p-value is the share of ``draws`` null means at least as large as the observed mean.
    """
    y, observed, parties, s = inputs["y"], inputs["observed"], inputs["parties"], inputs["fit"]["s"]
    units = []
    for n in np.where(inputs["types"] == "intra-party split")[0]:
        for party in ("D", "R"):
            members = (parties == party) & observed[:, n]
            if members.sum() < 4:
                continue
            majority = float(y[members, n].mean() >= 0.5)
            defectors = np.where(members & (y[:, n] != majority))[0]
            loyalists = np.where(members & (y[:, n] == majority))[0]
            if len(defectors) < 2 or len(loyalists) < 1:
                continue
            within = np.mean([s[defectors[a], defectors[b]] for a, b in zip(*np.triu_indices(len(defectors), 1))])
            across = np.mean([s[i, j] for i in defectors for j in loyalists])
            if across == 0 or np.isnan(within) or np.isnan(across):
                continue
            units.append((np.concatenate([defectors, loyalists]), len(defectors), within / across))
    ratios = np.array([u[2] for u in units])
    observed_mean = float(ratios.mean())
    null_means = np.zeros(draws)
    for draw in range(draws):
        draw_ratios = []
        for members, n_def, _ in units:
            perm_def = rng.choice(members, size=n_def, replace=False)
            perm_loy = members[~np.isin(members, perm_def)]
            within = np.mean([s[perm_def[a], perm_def[b]] for a, b in zip(*np.triu_indices(len(perm_def), 1))])
            across = np.mean([s[i, j] for i in perm_def for j in perm_loy])
            r = within / across if across != 0 else float("nan")
            draw_ratios.append(r if not np.isnan(r) else 0.0)
        null_means[draw] = float(np.mean(draw_ratios))
    return {"units": len(units), "share_ratio_above_one": float((ratios > 1).mean()),
            "mean_ratio": observed_mean, "median_ratio": float(np.median(ratios)),
            "permutation_p": float((1 + np.sum(null_means >= observed_mean)) / (draws + 1))}


def residual_correlation_test(inputs: dict, rng, draws: int = 5000, min_shared: int = 15) -> list[dict]:
    """Do connected same-party pairs have more correlated latent-only residuals? (Section 3.3.2, test ii)

    On intra-party split roll calls, the residual of a vote is y - p (latent-only prediction). For every same-party
    senator pair with at least ``min_shared`` split roll calls on which both voted (and non-constant residuals),
    the pairs' residual correlation is computed; a pair is connected when its fitted S weight exceeds
    ``config.EDGE_CUTOFF``. The statistic is the mean correlation of connected pairs minus that of unconnected
    pairs, computed separately for each party; the null redraws which pairs are connected (same number) and the
    one-sided p-value is the share of ``draws`` null gaps at least as large as the observed gap. In every draw
    the connected group is sampled first, then the unconnected group.
    """
    y, observed, parties, s = inputs["y"], inputs["observed"], inputs["parties"], inputs["fit"]["s"]
    split = np.where(inputs["types"] == "intra-party split")[0]
    residuals = np.where(observed, y - inputs["p_latent"], np.nan)[:, split]
    cast = observed[:, split]
    out = []
    for party in ("D", "R"):
        idx = np.where(parties == party)[0]
        connected, unconnected = [], []
        for a in range(len(idx)):
            i = idx[a]
            for b in range(a + 1, len(idx)):
                j = idx[b]
                both = cast[i] & cast[j]
                if both.sum() < min_shared:
                    continue
                ri, rj = residuals[i, both], residuals[j, both]
                if ri.std() < 1e-8 or rj.std() < 1e-8:
                    continue
                corr = float(np.corrcoef(ri, rj)[0, 1])
                (connected if s[i, j] > config.EDGE_CUTOFF else unconnected).append(round(corr, 5))
        connected, unconnected = np.array(connected), np.array(unconnected)
        gap = float(connected.mean() - unconnected.mean())
        pooled = np.concatenate([connected, unconnected])
        null = np.array([rng.choice(pooled, size=len(connected), replace=False).mean()
                         - rng.choice(pooled, size=len(unconnected), replace=False).mean() for _ in range(draws)])
        out.append({"party": party, "connected_pairs": len(connected), "unconnected_pairs": len(unconnected),
                    "mean_corr_connected": float(connected.mean()), "mean_corr_unconnected": float(unconnected.mean()),
                    "gap_connected_minus_unconnected": gap,
                    "permutation_p": float((1 + np.sum(null >= gap)) / (draws + 1))})
    return out


# ------------------------------------------------------------------ output helpers

def format_p(p: float) -> str:
    return "$< 0.001$" if p < 0.001 else f"${p:.3f}$"


def format_signed(x: float) -> str:
    return f"${'+' if x >= 0 else '-'}{abs(x):.3f}$"


def error_table_tex(rows: pd.DataFrame, target_label: str) -> str:
    """LaTeX tabular of Tables 5, 6 and 10: model, MAE on the target votes, MAE on other votes, gap, p."""
    lines = ["\\begin{tabular}{l c c c c} \\toprule",
             f"    Model & {target_label} & Other MAE & Gap & $p$ \\\\ \\midrule"]
    for r in rows.itertuples():
        model = "Latent only" if r.model == "Latent only" else "Full $\\hat{L}+\\hat{S}$"
        lines.append(f"    {model} & {r.mae_target:.3f} & {r.mae_other:.3f} & {format_signed(r.gap)} "
                     f"& {format_p(r.permutation_p)} \\\\")
    lines.append("    \\bottomrule\n\\end{tabular}")
    return "\n".join(lines) + "\n"
