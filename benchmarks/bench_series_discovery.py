"""Ramanujan-inspired finite recurrence synthesis and exact independent audit."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from scientia_x.series_discovery import partitions, discover, evaluate
from metrology.series_audit import prove


def run(degree=4096):
    seed=partitions(128)
    branches=discover(seed)
    spec=[asdict(b) for b in branches]
    t=perf_counter_ns()
    proof=prove(spec,degree)
    proof_ns=perf_counter_ns()-t
    timings={"baseline":[],"recurrence":[]}
    for i in range(3):
        data={}
        for arm in (("baseline","recurrence") if i%2==0 else ("recurrence","baseline")):
            t=perf_counter_ns()
            data[arm]=partitions(degree) if arm=="baseline" else evaluate(branches,degree)
            timings[arm].append(perf_counter_ns()-t)
        if data["baseline"]!=data["recurrence"]:
            raise ArithmeticError("recurrence mismatch")
    values=data["baseline"]
    congruences=[]
    for prime in (5,7,11,13,17,19):
        for residue in range(prime):
            rows=values[residue::prime]
            if all(x%prime==0 for x in seed[residue::prime]) and rows:
                congruences.append(dict(modulus=prime,residue=residue,checked=len(rows),
                                        all_hold=all(x%prime==0 for x in rows)))
    return dict(observed_degree=128,proof=proof,branches=spec,proof_ns=proof_ns,
                timings=timings,speedup=median(timings["baseline"])/median(timings["recurrence"]),
                values_sha256=sha256(json.dumps(values).encode()).hexdigest(),
                congruences=congruences)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("output",type=Path)
    p=args.parse_args()
    p.output.write_text(json.dumps(run(),indent=2)+"\n")
