"""Degree-corrected stochastic block model (DC-SBM, Karrer and Newman 2011) fitted to the positive part of S (Section 3.4, Supplement S4).

The adjacency matrix is binary: A_ij = 1 if the fitted network S has s_ij > EDGE_CUTOFF (positive entries only), with a zero diagonal.
Blocks are estimated by greedy single-senator moves that maximize the profile DC-SBM log-likelihood; each search is started from
1000 uniformly random partitions and one regularized spectral clustering, and the best local optimum is kept. A move is evaluated
in O(K^2) from block-level edge counts.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

import config


def positive_adjacency(s: np.ndarray) -> np.ndarray:
    """Binary adjacency of the positive part of the fitted network S."""
    a = (s > config.EDGE_CUTOFF).astype(float)
    np.fill_diagonal(a, 0.0)
    return a


def profile_loglik(e: np.ndarray, kappa: np.ndarray) -> float:
    """Profile DC-SBM log-likelihood from block-pair edge counts ``e`` and block degree totals ``kappa``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = e / np.outer(kappa, kappa)
        terms = np.where(e > 0, e * np.log(ratio), 0.0)
    return float(terms.sum()) / 2


def refine(a: np.ndarray, z: np.ndarray, k: int, rng: np.random.Generator, max_sweeps: int = 200):
    """Greedy single-senator moves from labels ``z`` until no move improves the log-likelihood."""
    j = a.shape[0]
    z = z.copy()
    deg = a.sum(axis=1)
    m = np.eye(k)[z]
    node_block = a @ m                 # J x K: edges from each senator to each block
    e = m.T @ a @ m                    # K x K ordered-pair edge counts
    kappa = m.T @ deg
    current = profile_loglik(e, kappa)
    for _ in range(max_sweeps):
        improved = False
        for i in rng.permutation(j):
            r = z[i]
            ai = node_block[i]
            e1 = e.copy()
            e1[r, :] -= ai
            e1[:, r] -= ai
            best_s, best_ll = r, current
            for s in range(k):
                if s == r:
                    continue
                e2 = e1.copy()
                e2[s, :] += ai
                e2[:, s] += ai
                kappa2 = kappa.copy(); kappa2[r] -= deg[i]; kappa2[s] += deg[i]
                ll = profile_loglik(e2, kappa2)
                if ll > best_ll + 1e-10:
                    best_s, best_ll = s, ll
            if best_s != r:
                s = best_s
                e = e1
                e[s, :] += ai
                e[:, s] += ai
                kappa[r] -= deg[i]; kappa[s] += deg[i]
                node_block[:, r] -= a[:, i]
                node_block[:, s] += a[:, i]
                z[i] = s
                current = best_ll
                improved = True
        if not improved:
            break
    return z, current


def spectral_labels(a: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Regularized spectral clustering (Amini et al. 2013) used as one of the starting partitions."""
    from sklearn.cluster import KMeans
    j = a.shape[0]
    tau = a.sum(axis=1).mean()
    a_reg = a + tau / j
    d_inv = 1 / np.sqrt(a_reg.sum(axis=1))
    lap = d_inv[:, None] * a_reg * d_inv[None, :]
    values, vectors = np.linalg.eigh(lap)
    x = vectors[:, np.argsort(values)[::-1][:k]]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
    return KMeans(n_clusters=k, n_init=20, random_state=int(rng.integers(1 << 31))).fit_predict(x)


def relabel_by_first_appearance(z) -> tuple:
    """Relabel blocks in order of first appearance so that partitions can be compared exactly."""
    seen = {}
    return tuple(seen.setdefault(v, len(seen)) for v in z)


def fit_dcsbm(a: np.ndarray, k: int, restarts: int, seed: int) -> dict:
    """One search: a spectral start plus ``restarts`` uniform random starts; the highest log-likelihood is kept."""
    rng = np.random.default_rng(seed)
    j = a.shape[0]
    results = [refine(a, spectral_labels(a, k, rng), k, rng)]
    for _ in range(restarts):
        results.append(refine(a, rng.integers(0, k, size=j), k, rng))
    lls = np.array([r[1] for r in results])
    best = int(lls.argmax())
    best_key = relabel_by_first_appearance(results[best][0])
    hits = sum(1 for z, _ in results if relabel_by_first_appearance(z) == best_key)
    return {"labels": results[best][0], "loglik": float(lls[best]), "hits": hits, "starts": len(results),
            "spectral_reached_best": bool(relabel_by_first_appearance(results[0][0]) == best_key)}


def bic(loglik: float, k: int, j: int) -> float:
    """BIC of the DC-SBM: K(K+1)/2 block-pair rates plus J-K free degree parameters, times log of the number of senator pairs."""
    return -2 * loglik + (k * (k + 1) / 2 + (j - k)) * np.log(j * (j - 1) / 2)


def disagreement(z1: np.ndarray, z2: np.ndarray) -> int:
    """Number of senators assigned differently after the best one-to-one matching of block labels."""
    k = max(z1.max(), z2.max()) + 1
    table = np.zeros((k, k), dtype=int)
    for u, v in zip(z1, z2):
        table[u, v] += 1
    rows, cols = linear_sum_assignment(-table)
    return int(len(z1) - table[rows, cols].sum())


def parse_labels(text: str) -> np.ndarray:
    return np.array(list(map(int, text.split())))


def run_one(job: tuple) -> dict:
    """Worker for one (K, run) search; ``job`` = (k, run, seed, adjacency, restarts)."""
    k, run, seed, a, restarts = job
    fit = fit_dcsbm(a, k, restarts, seed)
    return {"K": k, "run": run, "seed": seed, "loglik": fit["loglik"], "bic": bic(fit["loglik"], k, a.shape[0]),
            "hits": fit["hits"], "starts": fit["starts"], "spectral_reached_best": fit["spectral_reached_best"],
            "labels": " ".join(map(str, fit["labels"]))}


def summarize_runs(runs) -> "pd.DataFrame":
    """Per K: BIC mean / sd over runs, log-likelihood spread, distinct partitions and pairwise disagreement between runs."""
    import pandas as pd
    rows = []
    for k, g in runs.groupby("K"):
        labels = [parse_labels(s) for s in g["labels"]]
        pairs = [disagreement(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
        rows.append({
            "K": k, "runs": len(g), "bic_mean": g["bic"].mean(), "bic_sd": g["bic"].std(ddof=0),
            "bic_min": g["bic"].min(), "bic_max": g["bic"].max(),
            "loglik_best": g["loglik"].max(), "loglik_worst": g["loglik"].min(),
            "loglik_range": g["loglik"].max() - g["loglik"].min(),
            "distinct_partitions": len({relabel_by_first_appearance(z) for z in labels}),
            "disagree_mean": float(np.mean(pairs)) if pairs else 0.0,
            "disagree_max": int(np.max(pairs)) if pairs else 0,
            "hits_mean": g["hits"].mean(), "hits_min": g["hits"].min(),
            "spectral_reached_best_runs": int(g["spectral_reached_best"].sum())})
    return pd.DataFrame(rows).sort_values("K").reset_index(drop=True)


def canonical_partitions(runs, senate):
    """Canonical partition per K: the run with the highest log-likelihood (ties: lowest seed), blocks numbered by first appearance.

    Returns (partitions, manifest) as data frames; ``partitions`` has one row per K and senator.
    """
    import pandas as pd
    part_rows, manifest_rows = [], []
    for k, g in runs.groupby("K"):
        g = g.sort_values(["loglik", "seed"], ascending=[False, True])
        best = g.iloc[0]
        z = np.array(relabel_by_first_appearance(parse_labels(best.labels)))
        dists = [disagreement(z, parse_labels(s)) for s in g.labels.iloc[1:]]
        manifest_rows.append({
            "congress": senate.congress, "K": k, "run": int(best.run), "seed": int(best.seed),
            "loglik": best.loglik, "bic": best.bic, "hits": int(best.hits), "starts": int(best.starts),
            "runs": len(g), "runs_reaching_best": int(sum(d == 0 for d in dists)) + 1,
            "max_disagreement_from_best": int(max(dists)) if dists else 0,
            "mean_disagreement_from_best": float(np.mean(dists)) if dists else 0.0})
        for i in range(len(senate.icpsr)):
            part_rows.append({"congress": senate.congress, "K": k, "icpsr": int(senate.icpsr[i]), "name": senate.names[i],
                              "party": senate.parties[i], "state": senate.states[i], "block": int(z[i])})
    return pd.DataFrame(part_rows), pd.DataFrame(manifest_rows)
