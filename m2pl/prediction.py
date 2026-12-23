"""Latent-only prediction and vote classification used in Sections 3.3-3.5.

The latent-only predictor of a senator's vote keeps L and sets S = 0. Because the intercept d_j is estimated
jointly with S, it is re-estimated for each senator by logistic regression on cast votes with L held fixed
(footnote to Section 3.3).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from m2pl.admm import factor_loadings


def recalibrated_intercepts(offsets, votes, observed, iterations=100):
    """Senator-specific intercepts maximizing the pseudolikelihood over cast votes with fixed offsets."""
    b = np.zeros(offsets.shape[0])
    for _ in range(iterations):
        p = expit(b[:, None] + offsets)
        gradient = ((p - votes) * observed).sum(axis=1)
        curvature = np.maximum((p * (1 - p) * observed).sum(axis=1), 1e-10)
        step = gradient / curvature
        b -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def latent_only_probabilities(l, votes, observed):
    """Predicted probability of a Yea vote for every senator and roll call using L alone."""
    l0 = l.copy()
    np.fill_diagonal(l0, 0.0)
    offsets = l0 @ votes
    return expit(recalibrated_intercepts(offsets, votes, observed)[:, None] + offsets)


def column_mean_where(values, mask):
    """Column means of ``values`` over entries where ``mask`` is True (NaN if a column has none)."""
    counts = mask.sum(axis=0)
    totals = (values * mask).sum(axis=0)
    return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)


def ideology_factor(a, parties):
    """Column of A most aligned with party membership, signed so that Republicans are positive."""
    sign = np.where(parties == "R", 1.0, np.where(parties == "D", -1.0, 0.0))
    keep = sign != 0
    corr = [float(np.corrcoef(a[keep, k], sign[keep])[0, 1]) for k in range(a.shape[1])]
    k = int(np.argmax(np.abs(corr)))
    return a[:, k] * np.sign(corr[k]), k


def extremity_percentile(ideology, parties):
    """Positional extremity: distance from the between-party midpoint, rank-transformed to [0, 1]."""
    means = {p: ideology[parties == p].mean() for p in ("D", "R") if (parties == p).any()}
    midpoint = np.mean(list(means.values())) if means else float(np.median(ideology))
    order = np.abs(ideology - midpoint).argsort().argsort()
    return order / max(len(order) - 1, 1)


def classify_vote(chamber_minority, dem_yea, rep_yea):
    """Vote type (Section 3.3): consensus, intra-party split, party-line or mixed.

    consensus:         the chamber minority is below 15%
    intra-party split: at least one party has an internal minority of at least 25%
    party-line:        the parties' Yea shares differ by at least 50 points and each party's internal
                       minority is at most 15%
    """
    if chamber_minority < 0.15:
        return "consensus"
    internal = [min(x, 1 - x) for x in (dem_yea, rep_yea) if np.isfinite(x)]
    if not internal:
        return "mixed"
    if max(internal) >= 0.25:
        return "intra-party split"
    if np.isfinite(dem_yea) and np.isfinite(rep_yea) and abs(dem_yea - rep_yea) >= 0.5 and max(internal) <= 0.15:
        return "party-line"
    return "mixed"


def permutation_p_difference(values, mask, rng, draws=10000):
    """Two-sided permutation p-value for mean(values[mask]) - mean(values[~mask])."""
    if not mask.any() or mask.all():
        return float("nan")
    observed = float(values[mask].mean() - values[~mask].mean())
    null = np.empty(draws)
    for b in range(draws):
        permuted = rng.permutation(mask)
        null[b] = values[permuted].mean() - values[~permuted].mean()
    return float((1 + np.sum(np.abs(null) >= abs(observed))) / (draws + 1))


__all__ = ["recalibrated_intercepts", "latent_only_probabilities", "column_mean_where", "ideology_factor",
           "extremity_percentile", "classify_vote", "permutation_p_difference", "factor_loadings"]
