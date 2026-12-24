"""Recompute independent latency outcomes. Optionally quarantine regressions."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from axiom_gtc.tile_study import audit, digest


def run(directory, report, withdraw):
    seen = set()
    rows = report["results"]
    summaries = []
    for row in rows:
        key = row["key"]
        if digest(key) in seen:
            raise ValueError("duplicate shape")
        seen.add(digest(key))
        summaries.append(dict(width=key["width"], bits=key["bits"], length=key["length"],
                              **audit(directory, row)))
    if not rows:
        raise ValueError("empty report")
    if withdraw:
        for row in rows:
            audit(directory, row, withdraw=True)
    return dict(results=summaries, withdrawals=sum(r["regressed"] for r in summaries) if withdraw else 0,
                median_ratio=median(p["ns"][0]/p["ns"][1] for r in rows for p in r["pairs"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--withdraw", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.directory, json.loads(args.report.read_text()), args.withdraw), indent=2))
