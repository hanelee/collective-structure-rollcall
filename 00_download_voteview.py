"""Download the Voteview exports used in the paper (Section 3.1) for the 101st and 114th Senates.

For each Congress c in {101, 114} three files are written to data/voteview/:
  S{c}_members.csv    member metadata (party, state, DW-NOMINATE scores)
  S{c}_votes.csv      one row per member and roll call with the Voteview cast code
  S{c}_rollcalls.json roll call descriptions (date, question, policy area, bill number)
Existing files are never overwritten unless --force is given. After downloading, every file is compared with the
SHA-256 digest recorded in data/voteview_checksums.csv. Voteview revises its exports over time (members' DW-NOMINATE
scores and roll call classifications are re-estimated), so a mismatch is reported as a warning: the vote matrices
(cast codes) are expected to be stable, other columns may differ slightly from the files used for the paper.

Usage: python 00_download_voteview.py [--force] [--out DIR]
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import hashlib
import os
import urllib.request

import config

BASE = "https://voteview.com/static/data/out"
KINDS = {"members": "csv", "votes": "csv", "rollcalls": "json"}
CHECKSUMS = config.DATA / "voteview_checksums.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_name(congress: int, kind: str) -> str:
    return f"S{congress}_{kind}.{KINDS[kind]}"


def url(congress: int, kind: str) -> str:
    return f"{BASE}/{kind}/{file_name(congress, kind)}"


def download(address: str, destination: Path) -> None:
    """Download to a temporary file and move it into place once complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".part{os.getpid()}")
    request = urllib.request.Request(address, headers={"User-Agent": "m2pl-replication/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_checksums() -> dict:
    with open(CHECKSUMS, newline="") as handle:
        return {row["file"]: row["sha256"] for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite files that already exist")
    parser.add_argument("--out", type=Path, default=config.VOTEVIEW, help="target directory (default data/voteview)")
    args = parser.parse_args()
    expected = read_checksums()
    mismatches = 0
    for congress in config.CONGRESSES:
        for kind in KINDS:
            name = file_name(congress, kind)
            path = args.out / name
            if path.exists() and not args.force:
                status = "exists"
            else:
                download(url(congress, kind), path)
                status = "downloaded"
            digest = sha256(path)
            if digest == expected.get(name):
                verdict = "checksum OK"
            else:
                verdict = "WARNING checksum differs from data/voteview_checksums.csv"
                mismatches += 1
            print(f"{name}: {status}, {path.stat().st_size / 1024**2:.2f} MiB, {verdict}")
    if mismatches:
        print(f"\nWARNING: {mismatches} file(s) differ from the files used for the paper. Voteview revises its "
              "exports over time (DW-NOMINATE scores, roll call classifications and, rarely, individual votes), "
              "so small differences from the published results are expected with a newer download.")
    else:
        print("\nAll files match the checksums of the files used for the paper.")


if __name__ == "__main__":
    main()
