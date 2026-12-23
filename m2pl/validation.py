"""Helpers for the validation analyses of Section 3.2: spatial-model benchmarks, dyadic regression, table formatting."""
from __future__ import annotations

import numpy as np
from scipy import linalg, stats
from scipy.special import expit

RIDGE = 1e-3   # numerical stabilizer only; separable roll calls still saturate


# ----- Benchmarks for Table 1 ---------------------------------------------------------------------------------

def leave_one_out_group_probabilities(votes, observed, groups):
    """Smoothed leave-one-out Yea share of the senator's own party on each roll call."""
    p = np.full(votes.shape, np.nan)
    for group in np.unique(groups):
        members = groups == group
        obs = observed & members[:, None]
        counts = obs.sum(axis=0)[None, :]
        sums = (votes * obs).sum(axis=0)[None, :]
        rows = np.where(members)[0]
        minus_sums = sums - votes[rows] * observed[rows]
        minus_counts = counts - observed[rows]
        p[rows] = (minus_sums + 1.0) / (minus_counts + 2.0)
    return p


def cell_log_loss(votes, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(votes * np.log(p) + (1 - votes) * np.log1p(-p))


def fit_bill_logistic(x, y, ridge=RIDGE, iterations=60):
    """Newton ridge-logistic fit for one roll call; ``x`` includes the intercept column."""
    beta = np.zeros(x.shape[1])
    for _ in range(iterations):
        p = expit(x @ beta)
        gradient = x.T @ (y - p) - ridge * beta
        weights = np.maximum(p * (1 - p), 1e-9)
        hessian = (x.T * weights) @ x + ridge * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta


def spatial_predictions(coordinates, votes, observed, folds):
    """Probabilities from per-roll-call logistic regressions on fixed ideal points (NOMINATE).

    Returns the in-sample probabilities (bill parameters fitted on all cast votes) and the senator cross-validated
    probabilities (bill parameters fitted without the held-out fold of senators).
    """
    j_count, n_count = votes.shape
    design = np.column_stack([np.ones(j_count), coordinates])
    p_in = np.full(votes.shape, np.nan)
    p_cv = np.full(votes.shape, np.nan)
    for n in range(n_count):
        rows = observed[:, n]
        if rows.sum() < design.shape[1] + 2:
            continue
        beta = fit_bill_logistic(design[rows], votes[rows, n])
        p_in[:, n] = expit(design @ beta)
        for k in np.unique(folds):
            train = rows & (folds != k)
            test = folds == k
            if train.sum() < design.shape[1] + 2:
                p_cv[test, n] = expit(design[test] @ beta)
                continue
            beta_k = fit_bill_logistic(design[train], votes[train, n])
            p_cv[test, n] = expit(design[test] @ beta_k)
    return p_in, p_cv


def evaluation_metrics(votes, p, mask):
    """Log loss, accuracy and aggregate proportional reduction in error (APRE) over the cells in ``mask``.

    APRE = 1 - (total misclassified votes) / (total votes on the minority side of each roll call).
    """
    cells = mask & np.isfinite(p)
    loss = cell_log_loss(votes, np.where(np.isfinite(p), p, 0.5))
    correct = (p >= 0.5) == votes
    yea = (votes * cells).sum(axis=0)
    nay = cells.sum(axis=0) - yea
    minority = np.minimum(yea, nay)
    errors = ((~correct) & cells).sum(axis=0)
    total_minority = float(minority.sum())
    return {"log_loss": float(loss[cells].mean()), "accuracy": float(correct[cells].mean()),
            "apre": float(1 - errors.sum() / total_minority) if total_minority else np.nan}


# ----- Dyadic regression for Table 4 --------------------------------------------------------------------------

def dyadic_robust_regression(y, x, n_nodes, rows, cols):
    """OLS of dyadic outcomes ``y`` on the columns of ``x`` (plus an intercept) with dyadic-robust standard errors.

    The covariance is the node-clustered sandwich estimator of Fafchamps and Gubert (2007),
    B = B_node - B_HC0, and p-values come from a t distribution with ``n_nodes - 1`` degrees of freedom.
    """
    n_obs = len(y)
    x_aug = np.column_stack([np.ones(n_obs), x])
    p = x_aug.shape[1]
    xtx_inv = np.linalg.inv(x_aug.T @ x_aug)
    beta = xtx_inv @ x_aug.T @ y
    resid = y - x_aug @ beta
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    u = resid.reshape(-1, 1) * x_aug
    b_hc0 = u.T @ u
    node_to_obs = {g: [] for g in range(n_nodes)}
    for k in range(n_obs):
        node_to_obs[rows[k]].append(k)
        node_to_obs[cols[k]].append(k)
    b_node = np.zeros((p, p))
    for g in range(n_nodes):
        if node_to_obs[g]:
            score = np.sum(u[node_to_obs[g]], axis=0)
            b_node += np.outer(score, score)
    v_dyadic = xtx_inv @ (b_node - b_hc0) @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(v_dyadic), 0))
    p_values = 2.0 * stats.t.sf(np.abs(beta / se), n_nodes - 1)
    return {"beta": beta, "r2": r2, "se_dyadic": se, "p_dyadic": p_values}


def effective_rank(matrix):
    """Exponential of the entropy of the normalized squared eigenvalues of the Frobenius-normalized matrix."""
    norm = linalg.norm(matrix, "fro")
    matrix = matrix / norm if norm > 0 else matrix
    squared = np.sort(linalg.eigvalsh(matrix) ** 2)[::-1]
    p = squared / squared.sum()
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


# ----- Table formatting ---------------------------------------------------------------------------------------

def signed(x, digits=3):
    """LaTeX math string with an explicit sign, e.g. ``$+0.916$``."""
    return f"${x:+.{digits}f}$"
