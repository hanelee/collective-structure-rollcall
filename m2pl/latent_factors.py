"""Latent factors of the fitted component L: loadings, bill factors and their correlations (Section 3.2, Supplement S2).

The factor loadings A satisfy L = A A^T. ``m2pl.admm.factor_loadings`` returns the varimax-rotated loadings; the
principal-axis loadings (eigenvectors of L scaled by the square roots of the eigenvalues) are returned by
``principal_axis_loadings``. The bill factors are theta = A^T Y, evaluated on the vote matrix with nonvotes replaced by
the senator's party majority vote.
"""
from __future__ import annotations

import numpy as np

from m2pl.admm import factor_loadings
from m2pl.prediction import column_mean_where


def principal_axis_loadings(l, n_factors=2):
    """Leading eigenvectors of L scaled by the square roots of their eigenvalues (no rotation)."""
    values, vectors = np.linalg.eigh((l + l.T) / 2)
    order = np.argsort(values)[::-1][:n_factors]
    return vectors[:, order] * np.sqrt(values[order])


def bill_factors(loadings, votes):
    """Bill factors theta = A^T Y, an array of shape (number of factors, number of roll calls)."""
    return loadings.T @ votes


def party_yea_shares(votes, observed, parties):
    """Democratic and Republican Yea shares (p_D, p_R) per roll call, over cast votes only."""
    democrats = (parties == "D")[:, None] & observed
    republicans = (parties == "R")[:, None] & observed
    return column_mean_where(votes, democrats), column_mean_where(votes, republicans)


def correlation_matrix(rows, columns):
    """Pearson correlations between each row variable and each column variable (finite pairs only)."""
    out = np.zeros((len(rows), len(columns)))
    for i, x in enumerate(rows):
        for j, y in enumerate(columns):
            keep = np.isfinite(x) & np.isfinite(y)
            out[i, j] = np.corrcoef(x[keep], y[keep])[0, 1]
    return out


__all__ = ["factor_loadings", "principal_axis_loadings", "bill_factors", "party_yea_shares", "correlation_matrix"]
