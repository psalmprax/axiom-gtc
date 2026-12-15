"""Measure exact restriction on independently designed synthetic fixtures.

Run with full Git history: python benchmarks/order3_independent_holdback.py.
Both methods use the same fixed input and the same exact verifier; different
valid witnesses are permitted. Labels are verified before timing. A search
that exhausts a budget is not counted as either a witness or a proof.
"""
from fractions import Fraction
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from order3_end_to_end import SHAPE, TARGET, dense_oracle
from order3_support_baseline import trim_then_search
from order3_independent_fixtures import manifest

REPEATS = 13
BUDGET = 256


def modules():
    if os.environ.get("AX_BENCH_LOCAL_EXACT_MODULES") == "1":
        from axiom_gtc import legacy_sparse, sparse_certificates
        return legacy_sparse, sparse_certificates
    sys.path.insert(0, str(Path("src").resolve()))
    from order3_prefilter import _load
    return _load()


def trial(search, verifier, shape, raw_entries, prime):
    ticks = [perf_counter_ns()]
    convert = int if prime is not None else Fraction
    prepared = tuple((tuple(coord), convert(value)) for coord, value in raw_entries)
    ticks.append(perf_counter_ns())
    output = search(shape, prepared, prime=prime, candidate_budget=BUDGET)
    ticks.append(perf_counter_ns())
    status = output["status"]
    if status != "found":
        return status, None, tuple(b - a for a, b in zip(ticks, ticks[1:]))
    maps = output["maps"]
    payload = verifier.encode_sparse_restriction_json(shape, prepared, SHAPE, TARGET, maps, prime=prime)
    ticks.append(perf_counter_ns())
    if not verifier.verify_sparse_json(payload):
        raise RuntimeError("wire replay rejected")
    ticks.append(perf_counter_ns())
    if dense_oracle(prepared, maps, prime) != TARGET:
        raise RuntimeError("independent exact execution disagrees")
    ticks.append(perf_counter_ns())
    return status, payload, tuple(b - a for a, b in zip(ticks, ticks[1:]))


def main():
    before, after = modules()
    arms = (trim_then_search(before.discover_order3_subrank2), after.discover_order3_subrank2)
    for case in manifest():
        name, shape, entries, prime, expected = (case[k] for k in ("name", "shape", "entries", "prime", "expected"))
        raw = tuple((tuple(coord), str(value)) for coord, value in entries)
        digest = case["input_sha256"]
        samples = [[], []]
        statuses = [[], []]
        controls = [None, None]
        for i in range(2):
            status, payload, _ = trial(arms[i], after, shape, raw, prime)
            if status == "found":
                falsified = json.loads(payload)
                falsified["target"] = []
                if after.verify_sparse_json(json.dumps(falsified).encode()):
                    raise RuntimeError(f"false-target control accepted: {name} arm {i}")
                controls[i] = "false target rejected"
        for rep in range(REPEATS):
            for i in ((0, 1) if rep % 2 == 0 else (1, 0)):
                status, _, elapsed = trial(arms[i], after, shape, raw, prime)
                statuses[i].append(status)
                samples[i].append(elapsed)
        medians = [median(map(sum, arm)) for arm in samples]
        consistent = all(set(arm) == {expected} for arm in statuses)
        print(json.dumps({"case": name, "input_sha256": digest,
                          "expected": expected, "observed": statuses,
                          "comparability": "matched" if consistent else "status mismatch",
                          "negative_controls": controls, "medians_ns": medians,
                          "baseline_over_candidate": medians[0] / medians[1] if consistent else None,
                          "samples_ns": samples}, separators=(",", ":")))


if __name__ == "__main__":
    main()
