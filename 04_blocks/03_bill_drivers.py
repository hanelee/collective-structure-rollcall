"""Top bill drivers of the DC-SBM blocks: Table 8 (Section 3.4), Table 12 (Section 3.5.2), Supplement Tables S2 and S3.

For every roll call, the mean centered residual coproduct of a block is the average over pairs of block members who both voted of
(y_i - phat_i)(y_j - phat_j), with phat the latent-only predicted Yea probability. The ten roll calls with the largest values are the
block's top bill drivers (``m2pl/block_drivers.py``). Blocks B1..BK are ordered by mean positional extremity and named in
``m2pl/block_labels.py``; K = 6 for the 101st Senate and K = 5 for the 114th.

The issue-domain phrases of Tables 8 and 12 summarize the ten drivers by hand. They are reproduced here from explicit lookups
(``TABLE8_PHRASES``, ``TABLE12_TOPICS``): a phrase is listed with the roll calls of the block's ten drivers that it describes, and the
script checks that those roll calls are among the drivers. The top-ten lists are written next to the tables so the labels can be audited.

Usage: python 04_blocks/03_bill_drivers.py
Writes:
  results/blocks/bill_drivers_S101.csv, bill_drivers_S114.csv      the ten top drivers of every block
  output/tables/table08_bill_drivers_S101.{csv,tex}                 Table 8 (three issue-domain phrases per block)
  output/tables/table08_top_ten_drivers_S101.csv                    the lists behind Table 8
  output/tables/table12_bill_drivers_S114.{csv,tex}                 Table 12
  output/tables/table12_top_ten_drivers_S114.csv                    the lists behind Table 12
  output/tables/tableS2_top_drivers_S101.{csv,tex}                  Supplement Table S2 (top five distinct bills per block)
  output/tables/tableS3_top_drivers_S114.{csv,tex}                  Supplement Table S3
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re

import numpy as np
import pandas as pd

import config
from m2pl import block_drivers as bd
from m2pl.block_labels import BLOCK_LABELS

# --------------------------------------------------------------------------------------------------------------
# Table 8 (101st Senate). Each block has three phrases; each phrase is listed with the roll calls (among the block's
# ten strongest drivers) that it describes. The roll calls are the audit trail of the hand-written summary.
TABLE8_PHRASES = {
    "B1": [("Energy tax (windfall profit)", [600]),
           ("Campaign spending limits", [513, 514, 504, 501]),
           ("Civil rights and housing", [422, 443])],
    "B2": [("Social welfare", [321, 99, 435, 102]),
           ("Budget deficit reduction", [47, 58]),
           ("Appropriations (Commerce, transportation)", [622, 633])],
    "B3": [("Foreign aid and drug policy", [125, 65]),
           ("Farm produce marketing agreements", [497, 496, 488, 475]),
           ("Campaign finance and taxes", [500, 600])],
    "B4": [("Energy and environment", [358, 167]),
           ("Foreign aid and defense funding", [192, 331]),
           ("Budget and Senate procedure", [58, 623, 633])],
    "B5": [("Peanut price supports", [485]),
           ("Energy and fuel regulation", [343, 85]),
           ("Gun control and flag amendment", [414, 440])],
    "B6": [("Business mandates", [37, 290]),
           ("Foreign policy", [129, 79]),
           ("Impeachment and constitutional votes", [23, 263, 439])],
}

# --------------------------------------------------------------------------------------------------------------
# Table 12 (114th Senate): the three highest-ranked distinct bills of each block, each named by a short topic.
# ROLL_TOPIC names a bill by roll call where one bill carries two topics; TOPIC names a bill otherwise.
ROLL_TOPIC = {395: "Regional commissions appr. (HR2028)", 402: "Environmental infrastructure appr. (HR2028)",
              500: "Energy and water appr. (HR2028)", 292: "Tax (HR1314)", 294: "Tax (HR1314)", 187: "Trade (HR1314)"}
TOPIC = {"HR2578": "Firearms transfers (HR2578)", "PN1152": "Education Secretary nomination (PN1152)",
         "SJRES28": "USDA catfish rule (SJRES28)", "S764": "Sea Grant (S764)", "HR644": "Trade facilitation (HR644)",
         "HR1295": "African trade preferences (HR1295)", "PN4": "Attorney General nomination (PN4)",
         "HR26": "Substitute amendment (HR26)", "S754": "Cybersecurity (S754)", "S2943": "Defense authorization (S2943)",
         "HR2": "Medicare physician payment (HR2)", "HR2029": "Military construction appr. (HR2029)",
         "S1177": "Education (S1177)", "HR1314": "Trade (HR1314)", "HR2146": "Public-safety retirement (HR2146)",
         "SCONRES11": "Budget resolution (SCONRES11)", "HR3762": "Refugee screening (HR3762)",
         "HR2577": "Zika appr. (HR2577)", "HR1735": "Defense authorization (HR1735)",
         "HR2028": "Environmental infrastructure appr. (HR2028)", "HR719": "TSA investigators (HR719)"}

# Supplement Tables S2 (101st Senate) and S3 (114th Senate): description of the highest-ranked roll call of each bill shown,
# keyed by (block, roll call number).
SUPPLEMENT_DESCRIPTION = {
    101: {
        ("B1", 328): "Armenian Genocide remembrance day", ("B1", 513): "Strike provisions, candidate spending limits",
        ("B1", 443): "Housing Opportunity Zones", ("B1", 422): "Prohibition of disability discrimination",
        ("B1", 320): "Voluntary teacher assessment program",
        ("B2", 321): "Healthy Start demonstration grant program", ("B2", 47): "Budget financing provisions",
        ("B2", 99): "Supplemental earned income credit for families with young children",
        ("B2", 58): "Calling for further deficit reduction", ("B2", 435): "Permit HOP funds for rental assistance",
        ("B3", 125): "Mexico's anti-narcotics efforts", ("B3", 497): "Horticultural crop grading agreements",
        ("B3", 150): "Block funding for Idaho isotope separation plant",
        ("B3", 46): "Membership of the Resolution Trust Corporation oversight board",
        ("B3", 600): "Windfall profit tax on domestic crude oil",
        ("B4", 358): "Renewable energy regulatory incentives", ("B4", 167): "Oil spill liability, cleanup costs",
        ("B4", 331): "Older American volunteer program benefits", ("B4", 58): "Deficit reduction",
        ("B4", 633): "Prevent cuts to Pennsylvania highway funding",
        ("B5", 485): "Repeal peanut quota and price supports", ("B5", 602): "FY1991 budget reconciliation",
        ("B5", 343): "Oxygenated fuel mandate to reduce CO pollution",
        ("B5", 115): "Exclude undocumented immigrants from census apportionment",
        ("B5", 528): "Pilot drug addiction treatment for mothers",
        ("B6", 37): "Compensatory time off in lieu of overtime pay", ("B6", 547): "Corporate average fuel economy standards",
        ("B6", 129): "Restrict U.S. firms' trade with Cuba", ("B6", 580): "Funds for children's and elderly health programs",
        ("B6", 290): "Limit small business compliance cost",
    },
    114: {
        ("B1", 235): "Parental notification under Elementary and Secondary Education Act",
        ("B1", 395): "Eliminate funding for regional commissions", ("B1", 141): "Update Medicare physician payment rates",
        ("B1", 337): "Military construction and Veterans Affairs appropriations",
        ("B1", 449): "Allow Attorney General to delay or deny firearms transfers",
        ("B2", 1): "Substitute amendment",
        ("B2", 282): "Limit liability protections for cybersecurity privacy violations",
        ("B2", 215): "FY2016 defense authorization", ("B2", 461): "Change effective date",
        ("B2", 361): "Reauthorize trade facilitation and enforcement",
        ("B3", 85): "Cornyn amdt. on President's FY2016 budget",
        ("B3", 323): "Restrict refugee admissions under security screening provisions",
        ("B3", 141): "Update Medicare physician payment rates", ("B3", 412): "Zika supplemental appropriations",
        ("B3", 375): "Confirm Secretary of Education",
        ("B4", 85): "Cornyn amdt. on President's FY2016 budget", ("B4", 425): "Disapprove USDA catfish inspection rule",
        ("B4", 323): "Restrict refugee admissions", ("B4", 215): "FY2016 defense authorization",
        ("B4", 141): "Update Medicare physician payment rates",
        ("B5", 85): "Cornyn amdt. on President's FY2016 budget",
        ("B5", 339): "Military construction and Veterans Affairs appropriations",
        ("B5", 164): "Cloture on Attorney General nomination",
        ("B5", 294): "Concur in House amendment to Bipartisan Budget Act of 2015",
        ("B5", 220): "Extend African Growth and Opportunity Act",
    },
}


def latex_escape(text: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(text))


def top_distinct_bills(drivers: pd.DataFrame, block: str, n: int) -> pd.DataFrame:
    """The ``n`` highest-ranked roll calls of a block, one per bill (the highest-ranked roll call of each bill)."""
    g = drivers[drivers.block == block].sort_values("rank")
    return g.drop_duplicates("bill_number").head(n)


def two_column_tabular(cells: dict, k: int) -> str:
    """Blocks B1..B(K/2 rounded up) on the left and the rest on the right, each cell a stack of short lines."""
    half = (k + 1) // 2
    rows = []
    for i in range(half):
        left = f"B{i + 1} & {cells[f'B{i + 1}']}"
        right = f"B{half + i + 1} & {cells[f'B{half + i + 1}']}" if f"B{half + i + 1}" in cells else " & "
        rows.append(f"{left} & {right}")
    return ("\\begin{tabular}{l l l l} \\toprule\nBlock & Domain & Block & Domain \\\\ \\midrule\n"
            + " \\\\[4pt]\n".join(rows) + " \\\\ \\bottomrule\n\\end{tabular}")


def stack(lines) -> str:
    return "\\begin{tabular}[t]{@{}l@{}}" + " \\\\ ".join(latex_escape_phrase(x) for x in lines) + "\\end{tabular}"


def latex_escape_phrase(text: str) -> str:
    return str(text).replace("&", "\\&")


def table08(drivers: pd.DataFrame, out) -> None:
    """Table 8: three issue-domain phrases per block of the 101st Senate, with the top-ten lists behind them."""
    rows, cells = [], {}
    for block, phrases in TABLE8_PHRASES.items():
        rolls = set(drivers[drivers.block == block].rollnumber)
        for phrase, supporting in phrases:
            missing = set(supporting) - rolls
            assert not missing, f"{block} '{phrase}': roll calls {missing} are not among the block's top ten drivers"
        label = BLOCK_LABELS[101][int(block[1:]) - 1]
        rows.append({"block": block, "block_label": label, **{f"domain_{i + 1}": p for i, (p, _) in enumerate(phrases)},
                     "supporting_rolls": " | ".join(f"{p}: {', '.join(map(str, r))}" for p, r in phrases)})
        cells[block] = stack([p for p, _ in phrases])
    pd.DataFrame(rows).to_csv(out / "table08_bill_drivers_S101.csv", index=False)
    (out / "table08_bill_drivers_S101.tex").write_text(two_column_tabular(cells, 6) + "\n")
    listing = drivers.drop(columns="column").copy()
    domain = {(b, r): p for b, phrases in TABLE8_PHRASES.items() for p, rs in phrases for r in rs}
    listing["domain_phrase"] = [domain.get((b, r), "") for b, r in zip(listing.block, listing.rollnumber)]
    listing.to_csv(out / "table08_top_ten_drivers_S101.csv", index=False)


def table12(drivers: pd.DataFrame, out) -> None:
    """Table 12: the three highest-ranked distinct bills of each block of the 114th Senate."""
    rows, cells = [], {}
    for block in [f"B{i + 1}" for i in range(5)]:
        g = top_distinct_bills(drivers, block, 3)
        names = []
        for roll, bill in zip(g.rollnumber, g.bill_number):
            name = ROLL_TOPIC.get(int(roll), TOPIC.get(bill))
            assert name is not None, f"{block}: no topic name for roll call {roll} (bill {bill})"
            names.append(name)
        rows.append({"block": block, "block_label": BLOCK_LABELS[114][int(block[1:]) - 1],
                     **{f"domain_{i + 1}": n for i, n in enumerate(names)}, "rolls": ", ".join(map(str, g.rollnumber))})
        cells[block] = stack(names)
    pd.DataFrame(rows).to_csv(out / "table12_bill_drivers_S114.csv", index=False)
    caption = ("\\captionsetup{width=\\linewidth}\n"
               "\\captionof{table}{Top bill drivers by block in the 114th Senate, ranked by mean within-block residual co-voting "
               "beyond the latent factor. Bill numbers are provided to highlight overlap across blocks. Appr.\\ denotes "
               "appropriation. \\label{table:bill_drivers_114}}")
    (out / "table12_bill_drivers_S114.tex").write_text(two_column_tabular(cells, 5) + "\n" + caption + "\n")
    drivers.drop(columns="column").to_csv(out / "table12_top_ten_drivers_S114.csv", index=False)


def supplement_table(drivers: pd.DataFrame, congress: int, k: int, out, number: str) -> None:
    """Supplement Table S2 / S3: top five distinct bills per block; columns Block, Roll, Bill, Description, Yea %, Excess."""
    records, lines = [], []
    for bi in range(k):
        block = f"B{bi + 1}"
        g = top_distinct_bills(drivers, block, 5)
        for j, r in enumerate(g.itertuples()):
            text = SUPPLEMENT_DESCRIPTION[congress][(block, int(r.rollnumber))]
            yea = f"{round(100 * r.dem_yea_share)}/{round(100 * r.rep_yea_share)}/{round(100 * r.block_yea_share)}"
            records.append({"block": block, "roll": int(r.rollnumber), "bill": r.bill_number, "description": text,
                            "procedural": bool(r.procedural), "yea_percent_dem_rep_block": yea,
                            "excess": round(r.excess_covoting, 3)})
            dagger = "$^\\dagger$" if r.procedural else ""
            lines.append(f"{block if j == 0 else ''} & {int(r.rollnumber)} & {r.bill_number} & {latex_escape(text)}{dagger} "
                         f"& {yea} & {r.excess_covoting:.3f} \\\\")
        if bi < k - 1:
            lines.append("\\midrule")
    pd.DataFrame(records).to_csv(out / f"table{number}_top_drivers_S{congress}.csv", index=False)
    tex = ("\\begin{tabularx}{\\textwidth}{lrlXcc}\n\\toprule\nBlock & Roll & Bill & Description & Yea \\% (D/R/block) & Excess \\\\\n"
           "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n")
    (out / f"table{number}_top_drivers_S{congress}.tex").write_text(tex)


def main() -> None:
    config.ensure_dirs()
    (config.RESULTS / "blocks").mkdir(parents=True, exist_ok=True)
    out = config.TABLES
    for congress in config.CONGRESSES:
        inp = bd.load_block_inputs(congress)
        drivers = bd.top_bill_drivers(inp)
        drivers.drop(columns="column").to_csv(config.RESULTS / "blocks" / f"bill_drivers_S{congress}.csv", index=False)
        distinct = drivers.groupby("block").bill_number.nunique()
        print(f"S{congress}: K = {inp['k']} blocks; distinct bills among each block's ten drivers: {distinct.to_dict()}")
        if congress == 101:
            table08(drivers, out)
            supplement_table(drivers, 101, inp["k"], out, "S2")
        else:
            table12(drivers, out)
            supplement_table(drivers, 114, inp["k"], out, "S3")
    print("wrote results/blocks/bill_drivers_S*.csv and output/tables/table08*, table12*, tableS2*, tableS3*")


if __name__ == "__main__":
    main()
