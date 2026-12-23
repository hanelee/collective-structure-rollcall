"""Pseudolikelihood ADMM for the M2PL-Ising model (Section 2.2, Supplement S1).

Minimizes, over a positive semi-definite L and a symmetric S with M = L + S,

    -(1/N) log pseudolikelihood(M) + rho * ||L||_* + gamma * sum_{i != j} |s_ij| ,

where the pseudolikelihood (equation 3) is summed over cast votes only: nonvotes are not response variables.
Each senator's conditional distribution is evaluated given the other senators' votes, with nonvotes replaced
by the party majority vote (``votes``, see ``m2pl.data``).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

EDGE_CUTOFF = 1e-8


def _column_objective(mj, votes, y_j, observed_j, j, target, step):
    """Negative pseudolikelihood of senator j over cast votes plus the ADMM proximal term, and its gradient."""
    cols = np.asarray(observed_j, bool)
    n = int(cols.sum())
    if n == 0:
        raise ValueError(f"Senator {j} has no cast votes")
    k = mj @ votes[:, cols] + mj[j] * (0.5 - votes[j, cols])
    y = y_j[cols]
    f = (np.logaddexp(0, k).sum() - k @ y) / n + ((mj - target) ** 2).sum() / (2 * step)
    r = expit(k) - y
    g = votes[:, cols] @ r / n
    g[j] = 0.5 * r.sum() / n
    g += (mj - target) / step
    return f, g


def _update_m(m_prev, m_, u_m, votes, observed, step):
    j_count = votes.shape[0]
    out = np.empty((j_count, j_count))
    for j in range(j_count):
        target = m_[:, j] - u_m[:, j]
        if not np.asarray(observed[j], bool).any():
            out[:, j] = target
            continue
        res = minimize(_column_objective, m_prev[:, j], args=(votes, votes[j], observed[j], j, target, step),
                       jac=True, method="BFGS")
        out[:, j] = res.x
    return out


def _update_l(l_, u_l, step, rho):
    """Proximal operator of rho * nuclear norm restricted to the positive semi-definite cone."""
    w, t = np.linalg.eigh((l_ - u_l + (l_ - u_l).T) / 2)
    return (t * np.maximum(w - step * rho, 0)) @ t.T


def _update_s(s_, u_s, step, gamma):
    """Soft thresholding of the off-diagonal entries; the diagonal is not penalized."""
    s_u = s_ - u_s
    out = np.sign(s_u) * np.maximum(np.abs(s_u) - step * gamma, 0)
    np.fill_diagonal(out, np.diag(s_u))
    return out


def fit_admm(votes, observed, gamma, rho, step=10.0, tol=3e-5, max_iter=1500, warm=None):
    """One ADMM fit. ``warm`` is the ``state`` returned by a previous fit (for warm starts).

    Returns (m, l, s, state, n_iter, residuals, converged).
    """
    j_count = votes.shape[0]
    zeros = lambda: np.zeros((j_count, j_count))
    if warm is None:
        m_, l_, s_ = zeros(), zeros(), zeros()
        k = {x: zeros() for x in ("M", "L", "S", "M_", "L_", "S_")}
    else:
        m_, l_, s_, k = warm
        m_, l_, s_ = m_.copy(), l_.copy(), s_.copy()
        k = {x: v.copy() for x, v in k.items()}
    u_m, u_l, u_s = zeros(), zeros(), zeros()
    converged = False
    for iteration in range(max_iter):
        m = _update_m(k["M"], m_, u_m, votes, observed, step)
        l = _update_l(l_, u_l, step, rho)
        s = _update_s(s_, u_s, step, gamma)
        mb, lb, sb = m + u_m, l + u_l, s + u_s
        mbs = (mb + mb.T) / 6
        m_new = (mb + mb.T) / 3 + lb / 3 + sb / 3
        l_new = 2 * lb / 3 + mbs - sb / 3
        s_new = 2 * sb / 3 + mbs - lb / 3
        r_m, r_l, r_s = m - m_new, l - l_new, s - s_new
        d_m = (m_new - k["M_"]) / step
        d_l = (l_new - k["L_"]) / step
        d_s = (s_new - k["S_"]) / step
        u_m += r_m
        u_l += r_l
        u_s += r_s
        residuals = {"M primal": np.linalg.norm(r_m), "L primal": np.linalg.norm(r_l),
                     "S primal": np.linalg.norm(r_s), "M dual": np.linalg.norm(d_m),
                     "L dual": np.linalg.norm(d_l), "S dual": np.linalg.norm(d_s)}
        m_, l_, s_ = m_new, l_new, s_new
        if max(residuals.values()) / j_count < tol:
            converged = True
            break
        k = {"M": m, "L": l, "S": s, "M_": m_, "L_": l_, "S_": s_}
    return m, l, s, k, iteration, residuals, converged


def log_pseudolikelihood(m, votes, observed):
    """Log pseudolikelihood of M = L + S over cast votes (equation 3)."""
    d = np.diag(m)[:, None]
    k = m.T @ votes - d * votes + d / 2
    return float(-(np.logaddexp(0, k) - k * votes)[observed].sum())


def numerical_rank(l, relative_tol=1e-8):
    values = np.linalg.eigvalsh((l + l.T) / 2)
    return int((values > max(float(values.max()), 0.0) * relative_tol).sum())


def edge_count(s):
    """Number of nonzero off-diagonal pairs of the symmetric matrix S."""
    return int((np.abs(np.triu(s, 1)) > EDGE_CUTOFF).sum())


def bic(l, s, votes, observed):
    """BIC of Supplement S1: -2 log L + |M| log N, with |M| = J K - K(K-1)/2 + #{i <= j : s_ij != 0}."""
    j_count, n_bills = votes.shape
    k = numerical_rank(l)
    nonzero = int((np.abs(np.triu(s)) > EDGE_CUTOFF).sum())
    n_parameters = j_count * k - k * (k - 1) / 2 + nonzero
    return -2 * log_pseudolikelihood(l + s, votes, observed) + n_parameters * np.log(n_bills)


def conditional_probabilities(m, votes):
    """P(Y_jn = 1 | the other senators' votes) implied by M (equation 3)."""
    d = np.diag(m)[:, None]
    return expit(m @ votes - d * votes + d / 2)


def varimax(a, tol=1e-8, max_iter=500):
    j, k = a.shape
    rotation, old = np.eye(k), 0.0
    for _ in range(max_iter):
        b = a @ rotation
        u, singular, vt = np.linalg.svd(a.T @ (b ** 3 - b @ np.diag((b ** 2).sum(axis=0)) / j))
        rotation = u @ vt
        new = float(singular.sum())
        if new - old < tol:
            break
        old = new
    return a @ rotation


def factor_loadings(l):
    """Factor loadings A with L = A A^T, rotated by varimax (Supplement S2)."""
    values, vectors = np.linalg.eigh((l + l.T) / 2)
    keep = values > max(float(values.max()), 0.0) * 1e-9
    values, vectors = values[keep], vectors[:, keep]
    order = np.argsort(values)[::-1]
    a = vectors[:, order] * np.sqrt(values[order])
    return varimax(a) if a.shape[1] > 1 else a
