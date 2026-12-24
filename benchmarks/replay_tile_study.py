"""Recompute the final CPU study's timing gates and deployment decisions."""
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from collections import Counter
from axiom_gtc.tile_study import digest, read_history, selection, balanced


def replay(directory):
    report = json.loads((directory/"summary.json").read_text())
    seen, groups = set(), {}
    winners = Counter()
    for r in report["results"]:
        key, i = r["key"], r["priors"]
        group = (key["width"], key["bits"], key["length"])
        if (group, i) in seen or i not in (0, 1) or key["binary"] != report["binary"]:
            raise ValueError("inconsistent experiment identity")
        seen.add((group, i))
        history = read_history(directory, key)
        if len(history) != 2:
            raise ValueError("two generations required")
        row = history[i]
        if (any(r[k] != v for k, v in row["result"].items()) or
                r["tuning_ns"] != row["tuning_ns"] or r["probes"] != len(row["probes"])):
            raise ValueError("unreproducible summary")
        chosen = selection(history[:i+1], key)
        if (list(chosen) != r["selected"] or
                row["plan"]["methods"][2] != digest([key, r["proposed"]])):
            raise ValueError("unreproducible route")
        m = ("base" if max(chosen) == 1 else "fixed" if chosen == balanced(key["length"], 6)
             else "trial")
        winners[m] += 1
        groups.setdefault(group[:2], []).append(1. if m=="base" else r[m]["speedup"])
    expected = {(width, bits, n) for width in [64, 256] for bits in {b for _, b in groups}
                for n in (35, 43, 48)}
    if not groups or seen != {(g, i) for g in expected for i in [0, 1]}:
        raise ValueError("missing configurations")
    return dict(decisions=dict(winners), comparisons=len(seen),
                median_per_configuration={str(k): median(v) for k,v in groups.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
