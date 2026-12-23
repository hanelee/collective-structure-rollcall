"""Roll call data for the 101st and 114th Senates (Section 3.1) and the external networks (Section 3.2.2).

Vote coding follows Section 3.1: Yea (Voteview cast codes 1-3) is 1, Nay (codes 4-6) is 0, and nonvotes
(codes 7-9) are missing. Missing votes are excluded as response variables from the pseudolikelihood
(``observed`` is False) and, when used as conditioning variables for other senators, are replaced by the
majority vote of the senator's own party on that roll call (``votes``).
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

YEA = (1, 2, 3)
NAY = (4, 5, 6)
# Two Hawaii senators who shared a seat through a mid-Congress transition are excluded (Section 3.1).
EXCLUDED_ICPSR = {101: {14400, 10605}, 114: set()}
PARTY_LETTER = {100: "D", 200: "R"}   # every other party code (the two independents) is "I"
PROCEDURAL_TERMS = ("cloture", "motion to", "on the motion", "table the", "to table",
                    "point of order", "reconsider", "waive", "suspend the rules")


@dataclass
class Senate:
    congress: int
    icpsr: np.ndarray
    names: list
    parties: np.ndarray            # "D", "R" or "I"
    states: list
    nominate_dim1: np.ndarray
    nominate_dim2: np.ndarray
    rollnumbers: np.ndarray
    votes: np.ndarray              # J x N, 1 = Yea, 0 = Nay, nonvotes replaced by the party majority vote
    observed: np.ndarray           # J x N bool, True where the senator cast a Yea or Nay vote
    cast_code: np.ndarray          # J x N Voteview cast codes
    rollcalls: list = field(default_factory=list)   # one dict per roll call

    @property
    def tag(self) -> str:
        return f"S{self.congress}"

    @property
    def n_senators(self) -> int:
        return len(self.icpsr)

    @property
    def n_rollcalls(self) -> int:
        return self.votes.shape[1]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def party_majority_imputation(binary: np.ndarray, observed: np.ndarray, party_code: np.ndarray) -> np.ndarray:
    """Replace each nonvote by the majority vote of the senator's own party on that roll call."""
    out = binary.copy()
    for n in range(binary.shape[1]):
        chamber = binary[observed[:, n], n]
        chamber_majority = float(chamber.mean() >= 0.5) if chamber.size else 0.0
        for code in np.unique(party_code):
            members = party_code == code
            values = binary[members & observed[:, n], n]
            majority = float(values.mean() >= 0.5) if values.size else chamber_majority
            out[members & ~observed[:, n], n] = majority
    return out


def primary_issue(row: dict) -> str:
    """Issue label of a roll call: the first available Voteview issue code, else the vote question."""
    for key in ("clausen_codes", "peltzman_codes", "crs_policy_area", "issue_codes", "crs_subjects"):
        value = row.get(key)
        if isinstance(value, list) and value:
            return str(value[0])
        if value not in (None, "", []):
            return str(value)
    return str(row.get("vote_question") or "Uncategorized")


def is_procedural(row: dict) -> bool:
    """Descriptive text flag for procedural votes (cloture, motions to table, points of order, ...)."""
    text = " ".join(str(row.get(key) or "") for key in ("vote_question", "vote_desc", "dtl_desc")).lower()
    return any(term in text for term in PROCEDURAL_TERMS)


def load_senate(congress: int) -> Senate:
    """Load one Senate from the Voteview exports in ``data/voteview``."""
    members = [r for r in read_csv(config.VOTEVIEW / f"S{congress}_members.csv")
               if r.get("chamber", "Senate").lower() == "senate"]
    members.sort(key=lambda r: (int(float(r["icpsr"])), r.get("bioname", "")))
    rolls = json.loads((config.VOTEVIEW / f"S{congress}_rollcalls.json").read_text())
    rolls = sorted((r for r in rolls if r.get("chamber", "Senate").lower() == "senate"),
                   key=lambda r: int(float(r["rollnumber"])))
    rollnumbers = np.array([int(float(r["rollnumber"])) for r in rolls])
    member_row = {int(float(r["icpsr"])): i for i, r in enumerate(members)}
    roll_col = {int(n): i for i, n in enumerate(rollnumbers)}
    cast = np.full((len(members), len(rolls)), -1, dtype=np.int8)
    for row in read_csv(config.VOTEVIEW / f"S{congress}_votes.csv"):
        i, n = member_row.get(int(float(row["icpsr"]))), roll_col.get(int(float(row["rollnumber"])))
        if i is not None and n is not None:      # the presidential pseudo-record is not a senator
            cast[i, n] = int(float(row["cast_code"]))
    keep = (cast > 0).any(axis=1) & np.array(
        [int(float(r["icpsr"])) not in EXCLUDED_ICPSR[congress] for r in members])
    members = [r for r, k in zip(members, keep) if k]
    cast = cast[keep]
    observed = np.isin(cast, YEA + NAY)
    binary = np.isin(cast, YEA).astype(float)
    party_code = np.array([int(float(r.get("party_code") or 0)) for r in members])
    votes = party_majority_imputation(binary, observed, party_code)
    meta = []
    for row in rolls:
        issue = primary_issue(row)
        meta.append({
            "rollnumber": int(float(row["rollnumber"])),
            "date": row.get("date"),
            "bill_number": row.get("bill_number"),
            "vote_question": row.get("vote_question"),
            "vote_desc": row.get("vote_desc") or row.get("dtl_desc"),
            "congress_url": row.get("congress_url"),
            "policy_area": (row.get("crs_policy_area") or issue) if congress != 101 else issue,
            "procedural": is_procedural(row),
        })
    nominate1 = np.array([float(r.get("nominate_dim1") or np.nan) for r in members])
    nominate2 = np.array([float(r.get("nominate_dim2") or np.nan) for r in members])
    if congress == 101:
        # DW-NOMINATE scores as downloaded when the analysis was run (Voteview revises them over time).
        snapshot = {int(r["icpsr"]): r for r in read_csv(config.EXTERNAL / "nominate_S101.csv")}
        ids = [int(float(r["icpsr"])) for r in members]
        nominate1 = np.array([float(snapshot[i]["nominate_dim1"]) for i in ids])
        nominate2 = np.array([float(snapshot[i]["nominate_dim2"]) for i in ids])
    return Senate(
        congress=congress,
        icpsr=np.array([int(float(r["icpsr"])) for r in members]),
        names=[r.get("bioname", "") for r in members],
        parties=np.array([PARTY_LETTER.get(c, "I") for c in party_code]),
        states=[r.get("state_abbrev", "") for r in members],
        nominate_dim1=nominate1, nominate_dim2=nominate2,
        rollnumbers=rollnumbers, votes=votes, observed=observed, cast_code=cast, rollcalls=meta)


def load_fit(congress: int) -> dict:
    """The fitted model used throughout the paper (Section 2.2): matrices ``m``, ``l``, ``s`` and metadata."""
    fit = dict(np.load(config.FITS / f"fit_S{congress}.npz", allow_pickle=True))
    return fit


def load_external_networks() -> dict:
    """External networks for the 99 senators of the 101st Senate (Section 3.2.2, Supplement S3).

    Keys: icpsr, cosponsorship, committee, subcommittee, religion, veteran, military (J x J arrays,
    rows and columns in the order of ``load_senate(101).icpsr``).
    """
    return dict(np.load(config.EXTERNAL / "external_networks_S101.npz"))


def state_adjacency_distances(states: list) -> np.ndarray:
    """Shortest-path distance between senators' states on the state adjacency graph (0 = same state)."""
    import networkx as nx

    graph = nx.Graph()
    with open(config.EXTERNAL / "states_neighbors.txt") as handle:
        for line in handle:
            fields = [x.strip() for x in line.strip().split(",")]
            for neighbor in fields[1:]:
                graph.add_edge(fields[0], neighbor)
    graph.add_edge("AK", "HI")
    graph.add_edge("HI", "CA")
    n = len(states)
    out = np.full((n, n), np.nan)
    for i in range(n):
        out[i, i] = 0
        for j in range(i + 1, n):
            try:
                out[i, j] = out[j, i] = nx.shortest_path_length(graph, states[i], states[j])
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
    return out
