"""Measure repeated exact sparse matmul with only specified outputs requested.

Usage: PYTHONPATH=src python benchmarks/projected_sparse_plan.py
Optional: --native build/native/libaxiom_gtc_native.so; --rss for separately
executed per-case process peaks. No timing threshold or speed claim in CI.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter_ns
import tracemalloc

from axiom_gtc import NativeEngine, SparseTensor, contract_sparse
from axiom_gtc.coordinate_sparse_plan import (prepare_coordinate_contraction,
                                               prepare_coordinate_selected_values)
from projected_sparse_fixtures import fixtures

REPEATS = 9


def exact_oracle(case, left, right):
    _, a_shape, _, a_slots, b_slots, request, _ = case
    a, b = dict(zip(a_slots, left, strict=True)), dict(zip(b_slots, right, strict=True))
    return tuple(sum(a.get((i, k), 0)*b.get((k, j), 0) for k in range(a_shape[1]))
                 for i, j in request)


def tensor(shape, coordinates, values):
    return SparseTensor(shape, ((ix, value) for ix, value in zip(coordinates, values, strict=True) if value))


def full_then_select(case, contraction):
    _, a_shape, b_shape, a_slots, b_slots, request, _ = case

    def execute(left, right):
        a, b = tensor(a_shape, a_slots, left), tensor(b_shape, b_slots, right)
        result = dict(contraction(a, b, (1,), (0,), max_multiplications=10_000_000).entries)
        return tuple(result.get(ix, 0) for ix in request)

    return execute, None


def indexed_pushdown(case):
    _, _, _, a_slots, b_slots, request, _ = case
    rows, columns = defaultdict(dict), defaultdict(dict)
    for slot, (i, k) in enumerate(a_slots):
        rows[i][k] = slot
    for slot, (k, j) in enumerate(b_slots):
        columns[j][k] = slot

    empty = {}

    def execute(left, right):
        out = []
        for i, j in request:
            a, b = rows.get(i, empty), columns.get(j, empty)
            if len(a) <= len(b):
                result = sum(left[x]*right[b[k]] for k, x in a.items() if k in b)
            else:
                result = sum(left[a[k]]*right[y] for k, y in b.items() if k in a)
            out.append(result)
        return tuple(out)

    return execute, None


def prepared(case, selected_only=False, native=None, direct=False):
    _, a_shape, b_shape, a_slots, b_slots, request, _ = case
    a, b = tensor(a_shape, a_slots, (1,)*len(a_slots)), tensor(b_shape, b_slots, (1,)*len(b_slots))
    plan = (prepare_coordinate_selected_values if direct else prepare_coordinate_contraction)(
        a, b, (1,), (0,), output_coordinates=request)
    if selected_only:
        view = plan if direct else plan.selected_values_plan()
        execute = view.execute if native is None else lambda a, b: view.execute(a, b, native=native)
        return execute, view.packed_payload_bytes
    return lambda left, right: plan.execute(left, right).values, plan.packed_payload_bytes


def builders(native):
    result = {"python_full": lambda case: full_then_select(case, contract_sparse),
              "indexed_pushdown": indexed_pushdown, "prepared": prepared,
              "prepared_selected": lambda case: prepared(case, True),
              "direct_selected": lambda case: prepared(case, True, direct=True)}
    if native is not None:
        if native._projected_terms_i64 is not None:
            result["native_selected"] = lambda case: prepared(case, True, native)
            result["direct_native"] = lambda case: prepared(case, True, native, direct=True)
        result["native_full"] = lambda case: full_then_select(case, native.contract_sparse)
    return result


def load_cases():
    return dict((case[0], case) for case in fixtures())


def memory_child(a, b, native, trace_allocations):
    case = next(case for case in fixtures() if case[0] == a)
    if trace_allocations:
        tracemalloc.start()
    execute, payload = builders(native)[b](case)
    # Use separate subprocesses for real RSS and traced Python allocations,
    # so instrumentation overhead cannot inflate the RSS comparison.
    retained = tracemalloc.get_traced_memory()[0] if trace_allocations else None
    for left, right in case[-1]:
        execute(left, right)
    if trace_allocations:
        _, peak = tracemalloc.get_traced_memory()
        print(json.dumps({"python_peak_traced_bytes": peak,
                          "python_retained_setup_bytes": retained, "packed_bytes": payload}))
    else:
        scale = 1 if sys.platform == "darwin" else 1024
        print(json.dumps({"peak_rss_bytes": scale*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          "packed_bytes": payload}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--rss", action="store_true")
    parser.add_argument("--worker", nargs=2)
    parser.add_argument("--trace-allocations", action="store_true")
    args = parser.parse_args()
    native = NativeEngine(str(args.native.resolve())) if args.native else None
    if args.worker:
        memory_child(*args.worker, native, args.trace_allocations)
        return
    print(json.dumps({"environment": {"python": platform.python_version(),
          "machine": platform.machine(), "native": bool(native)}, "repeats": REPEATS},
          separators=(",", ":")))
    for name, case in load_cases().items():
        _, ash, bsh, a_slots, b_slots, request, frames = case
        manifest = hashlib.sha256(repr(case).encode()).hexdigest()
        records, execute = {}, {}
        build = builders(native)
        for arm, builder in build.items():
            t0 = perf_counter_ns()
            method, packed = builder(case)
            records[arm] = {"setup_ns": perf_counter_ns()-t0, "packed_bytes": packed, "samples_ns": []}
            execute[arm] = method
        expected = [exact_oracle(case, left, right) for left, right in frames]
        for arm, fn in execute.items():
            if fn(*frames[0]) != expected[0]:
                raise RuntimeError(f"exact result mismatch during warm-up: {name}, {arm}")
        arms = tuple(execute)
        for repeat in range(REPEATS):
            order = arms[repeat % len(arms):] + arms[:repeat % len(arms)]
            idx = repeat % len(frames)
            for arm in order:
                t0 = perf_counter_ns()
                result = execute[arm](*frames[idx])
                elapsed = perf_counter_ns()-t0
                if result != expected[idx]:
                    raise RuntimeError(f"exact result mismatch: {name}, {arm}, {idx}")
                records[arm]["samples_ns"].append(elapsed)
        for arm, record in records.items():
            record["median_ns"] = statistics.median(record["samples_ns"])
            if args.rss:
                cmd = [sys.executable, __file__, "--worker", name, arm]
                if args.native:
                    cmd += ["--native", str(args.native)]
                for extra in ([], ["--trace-allocations"]):
                    metrics = json.loads(subprocess.check_output(cmd + extra))
                    assert metrics["packed_bytes"] == record["packed_bytes"]
                    record.update((k, v) for k, v in metrics.items() if k != "packed_bytes")
        print(json.dumps({"case": name, "manifest_sha256": manifest, "shape": [ash,bsh],
                          "left_stored": len(a_slots), "right_stored": len(b_slots),
                          "requested": len(request), "frames": len(frames), "methods": records},
                          separators=(",", ":")))


if __name__ == "__main__":
    main()
