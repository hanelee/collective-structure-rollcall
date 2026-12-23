"""Top bill drivers and vote statistics of the DC-SBM blocks (Sections 3.4 and 3.5.2, Supplement S5).

Definitions
-----------
* Blocks B1, ..., BK are the DC-SBM blocks (``results/blocks/canonical_partitions_S{c}.csv``) numbered in order of
  increasing mean positional extremity of their members (Section 3.3 defines positional extremity).
* Latent-only prediction: predicted Yea probability that keeps the latent component L and sets S = 0
  (``m2pl.prediction.latent_only_probabilities``).
* Mean centered residual coproduct of a block on a roll call: the average over pairs of block members i < j who both cast
  a vote of (y_i - phat_i)(y_j - phat_j). It is large when the members deviate from the latent-only prediction in the same
  direction ("excess co-voting"). Roll calls with fewer than ``MIN_PAIRS`` such pairs are not ranked.
* Top bill drivers of a block: its ``N_DRIVERS`` roll calls with the largest mean centered residual coproduct.
* Block Yea share on a roll call: Yea share among the block's cast votes (NaN if fewer than ``MIN_BLOCK_VOTES`` were cast).
* Two blocks take opposite majority positions on a roll call when their Yea shares lie on opposite sides of 50%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from m2pl.admm import factor_loadings
from m2pl.block_labels import BLOCK_LABELS, BLOCKS_K
from m2pl.data import load_fit, load_senate
from m2pl.prediction import extremity_percentile, ideology_factor, latent_only_probabilities, column_mean_where

N_DRIVERS = 10          # drivers kept per block
MIN_PAIRS = 5           # a roll call is ranked for a block only if at least this many member pairs both voted
MIN_BLOCK_VOTES = 5     # block Yea shares need at least this many cast votes


def load_block_inputs(congress: int, k: int | None = None, partition_file=None) -> dict:
    """Votes, latent-only predictions and the DC-SBM blocks (ordered B1..BK by mean positional extremity).

    ``partition_file`` defaults to ``results/blocks/canonical_partitions_S{congress}.csv``."""
    k = k or BLOCKS_K[congress]
    senate, fit = load_senate(congress), load_fit(congress)
    assert np.array_equal(np.asarray(fit["icpsr"]), senate.icpsr), "fit and vote matrix senator orders differ"
    parties = senate.parties
    ideology, _ = ideology_factor(factor_loadings(fit["l"]), parties)
    extremity = extremity_percentile(ideology, parties)
    part = pd.read_csv(partition_file or config.RESULTS / "blocks" / f"canonical_partitions_S{congress}.csv")
    part = part[(part["congress"] == congress) & (part["K"] == k)].set_index("icpsr")
    assert len(part) == senate.n_senators, "partition does not cover every senator"
    raw = part.loc[senate.icpsr, "block"].to_numpy()
    order = sorted(np.unique(raw), key=lambda b: extremity[raw == b].mean())
    block = np.empty(len(raw), dtype=int)           # 0 = B1, ..., K - 1 = BK
    for rank, b in enumerate(order):
        block[raw == b] = rank
    assert len(order) == k
    y, observed = senate.votes, senate.observed
    return {"senate": senate, "fit": fit, "k": k, "y": y, "observed": observed, "parties": parties,
            "extremity": extremity, "block": block, "labels": BLOCK_LABELS[congress],
            "p_latent": latent_only_probabilities(fit["l"], y, observed)}


def block_yea_shares(inp: dict) -> np.ndarray:
    """K x J matrix of block Yea shares over cast votes (NaN if the block cast fewer than ``MIN_BLOCK_VOTES``)."""
    y, observed, block = inp["y"], inp["observed"], inp["block"]
    out = np.full((inp["k"], y.shape[1]), np.nan)
    for b in range(inp["k"]):
        mask = (block == b)[:, None] & observed
        share = column_mean_where(y, mask)
        out[b] = np.where(mask.sum(axis=0) >= MIN_BLOCK_VOTES, share, np.nan)
    return out


def party_yea_shares(inp: dict, parties: tuple) -> np.ndarray:
    """Yea share among cast votes of the senators belonging to ``parties`` (NaN if fewer than ``MIN_BLOCK_VOTES``)."""
    mask = np.isin(inp["parties"], parties)[:, None] & inp["observed"]
    return np.where(mask.sum(axis=0) >= MIN_BLOCK_VOTES, column_mean_where(inp["y"], mask), np.nan)


def mean_centered_residual_coproduct(inp: dict, members: np.ndarray) -> np.ndarray:
    """Mean over observed member pairs of (y_i - phat_i)(y_j - phat_j) for every roll call (NaN below ``MIN_PAIRS`` pairs)."""
    observed = inp["observed"]
    residual = np.where(observed, inp["y"] - inp["p_latent"], 0.0)
    pair_i, pair_j = np.triu_indices(len(members), 1)
    rows_i, rows_j = members[pair_i], members[pair_j]
    both = observed[rows_i] & observed[rows_j]
    products = residual[rows_i] * residual[rows_j]
    counts = both.sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.where(counts >= MIN_PAIRS, (products * both).sum(axis=0) / np.maximum(counts, 1), np.nan)


def top_bill_drivers(inp: dict, n_drivers: int = N_DRIVERS) -> pd.DataFrame:
    """The ``n_drivers`` roll calls with the largest mean centered residual coproduct, for every block."""
    senate = inp["senate"]
    y, observed = inp["y"], inp["observed"]
    chamber = column_mean_where(y, observed)
    dem = party_yea_shares(inp, ("D",))
    rep = party_yea_shares(inp, ("R",))
    shares = block_yea_shares(inp)
    rows = []
    for b in range(inp["k"]):
        members = np.where(inp["block"] == b)[0]
        excess = mean_centered_residual_coproduct(inp, members)
        order = np.argsort(-np.where(np.isfinite(excess), excess, -np.inf))
        for rank, n in enumerate(order[:n_drivers], 1):
            meta = senate.rollcalls[n]
            rows.append({
                "block": f"B{b + 1}", "block_label": inp["labels"][b], "rank": rank,
                "rollnumber": meta["rollnumber"], "date": meta["date"], "bill_number": meta["bill_number"],
                "description": meta["vote_desc"] or meta["vote_question"] or "",
                "vote_question": meta["vote_question"], "policy_area": meta["policy_area"],
                "procedural": bool(meta["procedural"]), "excess_covoting": float(excess[n]),
                "yea_share": float(chamber[n]), "dem_yea_share": float(dem[n]), "rep_yea_share": float(rep[n]),
                "block_yea_share": float(shares[b, n]), "column": int(n)})
    return pd.DataFrame(rows)


def opposite_majorities(shares: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean vectors over roll calls: blocks ``a`` and ``b`` take opposite majority positions; both shares are defined."""
    xa, xb = shares[a], shares[b]
    defined = ~np.isnan(xa) & ~np.isnan(xb)
    return ((xa > 0.5) != (xb > 0.5)) & defined, defined
