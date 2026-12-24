"""Measure cold end-to-end payback for the previously reported 120-state workload."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from bench_cold_routes import execute
from bench_linear_discovery import fixture


def run():
    system=fixture(("rank",120,8,303))
    results=[]
    for count in (1,3,32,473):
        # Distinct large indices avoid repeated-result memoization.
        queries=[2**40+303+257*i for i in range(count)]
        ns={"dense_cache":[],"certified":[]}
        for rep in range(5):
            answers={}
            for arm in (("certified","dense_cache") if rep%2 else ("dense_cache","certified")):
                tick=perf_counter_ns()
                choice,answers[arm]=execute(system,queries,arm,None)
                ns[arm].append(perf_counter_ns()-tick)
                if choice!=arm:
                    raise ValueError("unexpected fallback")
            if answers["certified"]!=answers["dense_cache"]:
                raise ArithmeticError("incorrect query result")
        results.append(dict(count=count,ns=ns,ratio=median(ns["dense_cache"])/median(ns["certified"])))
    return dict(spec=["rank",120,8,303],results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.parse_args().output.write_text(json.dumps(run(),indent=2)+"\n")
