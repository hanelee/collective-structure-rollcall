# Data

## Voteview roll call data (downloaded, not stored in the repository)

`00_download_voteview.py` downloads, for the 101st and 114th Senates, the Voteview exports
`S{congress}_members.csv`, `S{congress}_votes.csv` and `S{congress}_rollcalls.json` into `data/voteview/`
(Lewis, Poole, Rosenthal, Boche, Rudkin and Sonnet, *Voteview: Congressional Roll-Call Votes Database*,
https://voteview.com/). `data/voteview_checksums.csv` lists the SHA-256 checksums of the files used for the results in the paper.
Voteview revises its exports over time; if a checksum differs, small numerical differences (for example in DW-NOMINATE scores or in
issue codes) are possible.

## External data (stored in `data/external/`)

| File | Content | Used in |
|---|---|---|
| `external_networks_S101.npz` | Symmetric 99 x 99 matrices for the 101st Senate, rows and columns in `icpsr` order: `cosponsorship` (number of bills cosigned, as sponsor or cosponsor; Congress.gov sponsorship records), `committee` and `subcommittee` (numbers of shared committees and subcommittees; Senate committee rosters), `religion` and `veteran` (binary shared religious affiliation and shared military service; biographical sources, primarily Wikipedia and the CQ Almanac), `military` | Section 3.2.2, Table 4, Supplement S3 |
| `states_neighbors.txt` | State adjacency list; the geographic neighbor network connects senators who represent the same or neighboring states | Section 3.2.2, Table 4 |
| `senators_S101.csv` | ICPSR number, name, party and state of the 99 senators of the 101st Senate, in the order of the matrices above | Section 3.2.2 |
| `nominate_S101.csv` | DW-NOMINATE first and second dimension scores of the 99 senators of the 101st Senate as downloaded from Voteview when the analysis was run | Tables 1 and 2 |
| `leadership_S101.csv`, `leadership_S114.csv` | Elected floor leaders, whips, conference chairs and presidents pro tempore | Sections 3.4 and 3.5.2 |

The two Hawaii senators who shared a seat in the 101st Senate (ICPSR 14400 and 10605) are excluded throughout (Section 3.1).
