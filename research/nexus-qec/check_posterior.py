"""Enumerate all states of three tiny independent categorical locations."""
import itertools
from pathlib import Path
import subprocess
import sys


def check(directory, program, observables):
    locations = [[(1, 2), (4, 3)], [(5, 1), (2, 4)], [(6, 2), (3, 5)]]
    if observables == 2:
        locations[1].append((9, 3))
    header = "2 3 4 100" + (" 2" if observables == 2 else "")
    lines = [header]
    for location in locations:
        lines.append(str(len(location)) + " " + " ".join(f"{key} 0 {mass}" for key, mass in location))
    lines.extend(f"{syndrome} 0" for syndrome in range(4))
    run = subprocess.run([directory / program], input="\n".join(lines)+"\n",
                         text=True, capture_output=True, check=True, timeout=30)
    expected = [[0] * (2 << observables) for _ in range(4)]
    for events in itertools.product(*[[(0, 100)] + loc for loc in locations]):
        key, weight, faults = 0, 1, 0
        for outcome, factor in events:
            key ^= outcome
            weight *= factor
            faults += int(outcome != 0)
        row = expected[key & 3]
        if faults <= 2:
            row[key >> 2] += weight // 100
        row[(1 << observables) + (key >> 2)] += weight
    if [list(map(int, row.split())) for row in run.stdout.splitlines()] != expected:
        raise ValueError(f"{program} mass mismatch")


if __name__ == "__main__":
    check(Path(sys.argv[1]), "sparse_fused", 1)
    check(Path(sys.argv[1]), "joint_posterior", 2)
