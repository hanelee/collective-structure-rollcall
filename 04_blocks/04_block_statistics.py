"""Quoted block statistics of Section 3.4 (101st Senate) and Section 3.5.2 (114th Senate).

Section 3.4 (K = 6 blocks): numbers of roll calls on which two blocks of the same party split (block Yea shares over cast votes,
at least 5 cast votes in each block, differ by at least 50 percentage points), and the range of misclassification rates of the ten
most misclassified senators in each block (share of a senator's votes on the 20 worst-predicted party-line roll calls that the
latent-only predictor gets wrong; the ten senators shown in Figure 3).

Section 3.5.2 (K = 5 blocks): the block of each party leader and of the named senators; the overlap of the blocks' top ten bill
drivers; the Insurgent block's drivers (procedural votes, votes opposing the Establishment majority, policy areas); the share of
roll calls on which two blocks take opposite majority positions (block Yea shares on opposite sides of 50%); the Establishment
versus Center-right Republican splits; and the Moderate versus Liberal Democratic splits by defense authorization and trade bills.
"Democrats" in vote shares include the two independents who caucus with the Democrats.

Usage: python 04_blocks/04_block_statistics.py
Writes output/in_text/:
  section3_4_block_splits.csv, section3_4_split_roll_calls.csv, section3_4_misclassification.csv
  section3_5_2_leaders.csv, section3_5_2_bill_overlap.csv, section3_5_2_insurgent_drivers.csv, section3_5_2_statistics.csv,
  section3_5_2_opposite_majorities.csv, section3_5_2_establishment_vs_center_right.csv,
  section3_5_2_moderate_vs_liberal_democrats.csv, section3_5_2_moderate_vs_liberal_democrats_by_bill.csv
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from m2pl import block_drivers as bd
from m2pl import failures

OUT = config.OUTPUT / "in_text"
SPLIT_GAP = 0.5
# Bill-number lists defining the two topics of the Moderate versus Liberal Democratic splits (Section 3.5.2).
# HR1314 is the legislative vehicle for the trade legislation: the Senate took up this House tax bill and attached its trade
# measures to it as amendments (trade adjustment assistance, currency manipulation). HR2146 carried trade promotion
# authority and HR644 is the trade facilitation and enforcement act.
DEFENSE_AUTHORIZATION_BILLS = ["HR1735", "S2943"]
TRADE_BILLS = ["HR1314", "HR2146", "HR644"]
NAMED_SENATORS = {"Insurgent Republicans": ["CRUZ", "RUBIO", "LEE", "PAUL"],
                  "Liberal Democrats": ["SANDERS", "WARREN", "REID", "DURBIN", "SCHUMER"]}


def stat(rows: list, name: str, value, quoted=None, note: str = "") -> None:
    rows.append({"statistic": name, "value": value, "quoted_in_paper": quoted, "note": note})


def pct(x: float) -> float:
    return round(100 * x, 1)


# ----------------------------------------------------------------------------------------------- Section 3.4
def section_3_4() -> None:
    inp = bd.load_block_inputs(101)
    senate, shares = inp["senate"], bd.block_yea_shares(inp)
    pairs = [(1, 3, "Republicans: Moderate vs Center-right", 86), (0, 2, "Democrats: Southern vs Moderate", 11),
             (3, 5, "Republicans: Center-right vs Conservative", None), (2, 4, "Democrats: Moderate vs Liberal", None)]
    summary, roll_rows = [], []
    n_rolls = senate.n_rollcalls
    for a, b, description, quoted in pairs:
        defined = ~np.isnan(shares[a]) & ~np.isnan(shares[b])
        split = defined & (np.abs(shares[a] - shares[b]) >= SPLIT_GAP - 1e-12)
        names = f"B{a + 1} ({inp['labels'][a]}) vs B{b + 1} ({inp['labels'][b]})"
        summary.append({"blocks": names, "description": description, "n_split_roll_calls": int(split.sum()),
                        "n_roll_calls": n_rolls, "quoted_in_paper": quoted})
        for n in np.where(split)[0]:
            meta = senate.rollcalls[n]
            roll_rows.append({"blocks": f"B{a + 1} vs B{b + 1}", "rollnumber": meta["rollnumber"],
                              "bill_number": meta["bill_number"], "issue": meta["policy_area"],
                              "yea_share_first_block": shares[a, n], "yea_share_second_block": shares[b, n],
                              "description": (meta["vote_desc"] or "")[:110]})
    splits = pd.DataFrame(summary).astype({"quoted_in_paper": "Int64"})
    splits.to_csv(OUT / "section3_4_block_splits.csv", index=False)
    pd.DataFrame(roll_rows).to_csv(OUT / "section3_4_split_roll_calls.csv", index=False)
    print(splits.to_string(index=False))

    # Misclassification rates of the ten most misclassified senators (Figure 3), by block.
    f_inp = failures.load_inputs(101)
    columns = failures.worst_party_line_columns(f_inp)
    rate = failures.senator_misclassification_rate(f_inp, columns)
    eligible = np.isfinite(rate)
    top = np.argsort(-np.where(eligible, rate, -np.inf))[:10]
    quoted = {0: "75-90%", 1: "72-80%"}
    rows = []
    for b in range(inp["k"]):
        members = [i for i in top if inp["block"][i] == b]
        if not members:
            continue
        r = rate[members]
        rows.append({"block": f"B{b + 1}", "block_label": inp["labels"][b], "n_senators_in_top_ten": len(members),
                     "min_rate_percent": pct(r.min()), "max_rate_percent": pct(r.max()),
                     "range_text": f"{100 * r.min():.0f}-{100 * r.max():.0f}%", "quoted_in_paper": quoted.get(b, ""),
                     "senators": "; ".join(f"{senate.names[i].split(',')[0].title()} {100 * rate[i]:.0f}%" for i in members)})
    pd.DataFrame(rows).to_csv(OUT / "section3_4_misclassification.csv", index=False)
    print(pd.DataFrame(rows)[["block", "n_senators_in_top_ten", "range_text", "quoted_in_paper"]].to_string(index=False))


# --------------------------------------------------------------------------------------------- Section 3.5.2
def policy_area(meta: dict) -> str:
    area = meta["policy_area"]
    return "(none: nomination)" if area == meta["vote_question"] else area


def vote_table(inp: dict, columns, blocks: list, shares: np.ndarray, dem: np.ndarray, rep: np.ndarray) -> pd.DataFrame:
    """One row per roll call in ``columns``: bill, question, policy area and Yea percentages of ``blocks``, Democrats, Republicans."""
    rows = []
    for n in columns:
        meta = inp["senate"].rollcalls[n]
        row = {"rollnumber": meta["rollnumber"], "date": meta["date"], "bill_number": meta["bill_number"],
               "vote_question": meta["vote_question"], "policy_area": policy_area(meta)}
        for b in blocks:
            row[f"yea_percent_B{b + 1}_{inp['labels'][b].split()[0]}"] = round(100 * shares[b, n])
        row["yea_percent_democrats"] = round(100 * dem[n])
        row["yea_percent_republicans"] = round(100 * rep[n])
        row["description"] = (meta["vote_desc"] or "")[:110]
        rows.append(row)
    return pd.DataFrame(rows)


def section_3_5_2() -> None:
    inp = bd.load_block_inputs(114)
    senate, labels, block = inp["senate"], inp["labels"], inp["block"]
    shares = bd.block_yea_shares(inp)
    dem = bd.party_yea_shares(inp, ("D", "I"))
    rep = bd.party_yea_shares(inp, ("R",))
    drivers = bd.top_bill_drivers(inp)
    B = {name: i for i, name in enumerate(labels)}
    est, mod_d, cen, lib, ins = (B["Establishment Republicans"], B["Moderate Democrats"], B["Center-right Republicans"],
                                 B["Liberal Democrats"], B["Insurgent Republicans"])
    rows = []

    # --- leaders and named senators
    leaders = pd.read_csv(config.EXTERNAL / "leadership_S114.csv")
    by_icpsr = {int(i): n for n, i in enumerate(senate.icpsr)}
    leader_rows = []
    for r in leaders.itertuples():
        i = by_icpsr[int(r.icpsr)]
        leader_rows.append({"senator": senate.names[i], "party": senate.parties[i], "position": r.position,
                            "block": f"B{block[i] + 1}", "block_label": labels[block[i]]})
    for label, surnames in NAMED_SENATORS.items():
        for surname in surnames:
            hits = [i for i, n in enumerate(senate.names) if n.split(",")[0].upper() == surname]
            assert len(hits) == 1, surname
            i = hits[0]
            leader_rows.append({"senator": senate.names[i], "party": senate.parties[i], "position": "named in text",
                                "block": f"B{block[i] + 1}", "block_label": labels[block[i]]})
    leader_table = pd.DataFrame(leader_rows)
    establishment_roles = ("Majority Leader", "Majority Whip", "Republican Conference Chair", "President pro tempore")
    leader_table["quoted_in_paper"] = [
        f"B{est + 1} {labels[est]}" if p in establishment_roles
        else f"B{ins + 1} {labels[ins]}" if n.split(",")[0].upper() in NAMED_SENATORS["Insurgent Republicans"]
        else f"B{lib + 1} {labels[lib]}" if n.split(",")[0].upper() in NAMED_SENATORS["Liberal Democrats"]
        else "" for n, p in zip(leader_table.senator, leader_table.position)]
    leader_table.to_csv(OUT / "section3_5_2_leaders.csv", index=False)
    print(leader_table.to_string(index=False))

    # --- overlap of top ten drivers
    blocks_per_bill = drivers.groupby("bill_number").block.nunique().sort_values(ascending=False)
    overlap = pd.DataFrame({"bill_number": blocks_per_bill.index, "n_blocks_driven": blocks_per_bill.values,
                            "blocks": [", ".join(sorted(drivers[drivers.bill_number == b].block.unique()))
                                       for b in blocks_per_bill.index]})
    overlap.to_csv(OUT / "section3_5_2_bill_overlap.csv", index=False)
    stat(rows, "distinct bills among the top ten drivers of all five blocks", int(drivers.bill_number.nunique()), 22)
    stat(rows, "bills that drive all five blocks", " ".join(blocks_per_bill[blocks_per_bill == 5].index), "SCONRES11")
    stat(rows, "bills that drive exactly three blocks", " ".join(sorted(blocks_per_bill[blocks_per_bill == 3].index)),
         "HR2 HR2028 HR3762")
    for b in range(inp["k"]):
        n = drivers[drivers.block == f"B{b + 1}"].bill_number.nunique()
        stat(rows, f"distinct bills among the ten drivers of B{b + 1}", int(n),
             {0: 8, 1: 8, 2: 8, 3: 6, 4: 6}[b], "Supplement Table S3 caption: B4 and B5 have six")

    # --- Insurgent block drivers
    g = drivers[drivers.block == f"B{ins + 1}"].copy()
    columns = g["column"].to_numpy()
    g["policy_area"] = [policy_area(senate.rollcalls[n]) for n in columns]
    g["insurgent_yea_share"] = shares[ins, columns]
    g["establishment_yea_share"] = shares[est, columns]
    g["insurgent_votes_nay"] = g.insurgent_yea_share < 0.5
    g["opposes_establishment"] = (g.insurgent_yea_share > 0.5) != (g.establishment_yea_share > 0.5)
    g["procedural_and_opposing"] = g.procedural & g.opposes_establishment
    keep = ["rank", "rollnumber", "bill_number", "vote_question", "policy_area", "procedural", "opposes_establishment",
            "procedural_and_opposing", "insurgent_votes_nay", "insurgent_yea_share", "establishment_yea_share",
            "dem_yea_share", "rep_yea_share", "excess_covoting"]
    g[keep].to_csv(OUT / "section3_5_2_insurgent_drivers.csv", index=False)
    opposing = g[g.opposes_establishment]
    stat(rows, "Insurgent drivers that are procedural votes (of 10)", int(g.procedural.sum()), 8)
    stat(rows, "Insurgent drivers on which the Insurgent and Establishment majorities are on opposite sides (of 10)",
         int(g.opposes_establishment.sum()), 8)
    stat(rows, "Insurgent drivers that are both procedural and opposing", int(g.procedural_and_opposing.sum()), 7)
    stat(rows, "distinct measures among the opposing votes", int(opposing.bill_number.nunique()), 5)
    counts = opposing.bill_number.value_counts()
    stat(rows, "opposing votes by bill", "; ".join(f"{b} x{c}" for b, c in counts.items()),
         "HR2029 x2, HR1314 x3, PN4, HR1295, HR2028")
    stat(rows, "policy areas of the opposing votes (CRS policy area)",
         "; ".join(f"{a} {c}" for a, c in opposing.policy_area.value_counts().items()),
         "appropriations, trade, nominations")

    # --- opposite majorities over all roll calls
    names = [f"B{b + 1} {labels[b]}" for b in range(inp["k"])]
    pair_rows = []
    quoted_pairs = {(est, cen): 6.0, (cen, ins): 10.0, (est, ins): 15.1, (mod_d, lib): 7.2}
    for a in range(inp["k"]):
        for b in range(a + 1, inp["k"]):
            opposite, defined = bd.opposite_majorities(shares, a, b)
            pair_rows.append({"block_a": names[a], "block_b": names[b], "n_opposite_majority": int(opposite.sum()),
                              "n_roll_calls": int(defined.sum()), "percent": pct(opposite.sum() / defined.sum()),
                              "quoted_in_paper": quoted_pairs.get((a, b), "")})
    pd.DataFrame(pair_rows).to_csv(OUT / "section3_5_2_opposite_majorities.csv", index=False)

    opp_ec, ok = bd.opposite_majorities(shares, est, cen)
    stat(rows, "roll calls with a defined Establishment and Center-right majority", int(ok.sum()), 502)
    stat(rows, "Establishment vs Center-right opposite-majority roll calls", int(opp_ec.sum()), 30)
    stat(rows, "Establishment vs Center-right opposite-majority share (%)", pct(opp_ec.sum() / ok.sum()), 6.0)
    for a, b, q in ((cen, ins, 10.0), (est, ins, 15.1), (mod_d, lib, 7.2)):
        o, d = bd.opposite_majorities(shares, a, b)
        stat(rows, f"{labels[a]} vs {labels[b]} opposite-majority share (%)", pct(o.sum() / d.sum()), q)
    cols_ec = np.where(opp_ec)[0]
    same_as_dem = [(shares[est, n] > 0.5) == (dem[n] > 0.5) for n in cols_ec]
    stat(rows, "Establishment vs Center-right opposite-majority roll calls on which the Establishment majority is on the "
               "same side as the Democratic majority", int(sum(same_as_dem)), 30)
    table = vote_table(inp, cols_ec, [est, cen, ins], shares, dem, rep)
    table.to_csv(OUT / "section3_5_2_establishment_vs_center_right.csv", index=False)
    for bill, text in (("PN4", "Lynch cloture vote (PN4)"), ("HR2577", "Zika appropriations (HR2577)"),
                       ("S1177", "parental-notification amendment (S1177)")):
        sub = table[table.bill_number == bill]
        stat(rows, f"Establishment vs Center-right opposite-majority roll calls on {text}", int(len(sub)),
             "quoted as an example", "roll calls " + ", ".join(map(str, sub.rollnumber)))

    # --- Moderate vs Liberal Democrats
    opp_dl, ok_dl = bd.opposite_majorities(shares, mod_d, lib)
    cols_dl = np.where(opp_dl)[0]
    dl = vote_table(inp, cols_dl, [mod_d, lib], shares, dem, rep)
    topic = {b: "defense authorization" for b in DEFENSE_AUTHORIZATION_BILLS}
    topic.update({b: "trade" for b in TRADE_BILLS})
    dl["topic"] = dl.bill_number.map(topic).fillna("other")
    dl.to_csv(OUT / "section3_5_2_moderate_vs_liberal_democrats.csv", index=False)
    by_bill = dl.groupby("bill_number").agg(n_roll_calls=("rollnumber", "size"), topic=("topic", "first"),
                                            policy_area=("policy_area", "first")).reset_index()
    by_bill = by_bill.sort_values(["n_roll_calls", "bill_number"], ascending=[False, True])
    by_bill["roll_calls"] = [", ".join(map(str, dl[dl.bill_number == b].rollnumber)) for b in by_bill.bill_number]
    by_bill.to_csv(OUT / "section3_5_2_moderate_vs_liberal_democrats_by_bill.csv", index=False)
    in_topics = dl[dl.topic != "other"]
    stat(rows, "Moderate vs Liberal Democrats opposite-majority roll calls", int(len(dl)), 36)
    stat(rows, "roll calls with a defined Moderate and Liberal Democratic majority", int(ok_dl.sum()), 502)
    stat(rows, "defense authorization or trade roll calls among them", int(len(in_topics)), 17)
    stat(rows, "defense authorization or trade share of the opposite-majority roll calls (%)",
         pct(len(in_topics) / len(dl)), 47)
    for bill in DEFENSE_AUTHORIZATION_BILLS + TRADE_BILLS:
        stat(rows, f"Moderate vs Liberal Democrats opposite-majority roll calls on {bill}", int((dl.bill_number == bill).sum()),
             {"HR1735": 5, "S2943": 2, "HR1314": 6, "HR2146": 2, "HR644": 2}[bill])
    pd.DataFrame(rows).to_csv(OUT / "section3_5_2_statistics.csv", index=False)
    print(pd.DataFrame(rows)[["statistic", "value", "quoted_in_paper"]].to_string(index=False, max_colwidth=70))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    section_3_4()
    section_3_5_2()


if __name__ == "__main__":
    main()
