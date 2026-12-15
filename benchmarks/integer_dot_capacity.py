"""Reproducible capacity/latency comparison for one exact signed integer dot.

Run from repository root after building the release library:
  PYTHONPATH=src python benchmarks/integer_dot_capacity.py
Requires python-flint. Input generation, oracle, and warmup are not timed.
"""
import argparse
import hashlib
import json
from operator import mul
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

import flint

from axiom_gtc import NativeEngine, integer_dot

LENGTHS = (32, 256, 2048)
BITS = (31, 256, 1024, 1900, 2050)
REPEATS = 7


def vectors(length, bits):
    rng = random.Random((length << 16) + bits)
    def value():
        magnitude = (1 << (bits - 1)) | rng.getrandbits(bits - 1)
        return -magnitude if rng.getrandbits(1) else magnitude
    return tuple(value() for _ in range(length)), tuple(value() for _ in range(length))


def exact_flint_dot(a, b):
    # The canonical Python integer input/output conversion is charged.
    return int((flint.fmpz_mat(1, len(a), a) * flint.fmpz_mat(len(b), 1, b))[0, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("build/native/libaxiom_gtc_native.so"))
    args = parser.parse_args()
    engine = NativeEngine(str(args.native.resolve()))
    print(json.dumps({"environment": {"python": platform.python_version(),
          "machine": platform.machine(), "flint": flint.__version__,
          "libflint": str(flint.__FLINT_VERSION__)}, "repeats": REPEATS},
          separators=(",", ":")))
    for length in LENGTHS:
        for bits in BITS:
            a, b = vectors(length, bits)
            exact = sum(x*y for x, y in zip(a, b))
            bound = length * max(map(abs, a)) * max(map(abs, b))
            benches = {
                "direct": lambda: integer_dot(engine, a, b, domain="direct"),
                "modular": lambda: integer_dot(engine, a, b, domain="modular"),
                "auto": lambda: integer_dot(engine, a, b, domain="auto"),
                "flint": lambda: (exact_flint_dot(a, b), None),
                "python": lambda: (sum(map(mul, a, b)), None),
            }
            output = {}
            for name, run in benches.items():
                try:
                    value, plan = run()
                except ValueError as exc:
                    if name in {"flint", "python"}:
                        raise
                    output[name] = {"rejected": str(exc)}
                    continue
                if value != exact:
                    raise RuntimeError(f"wrong warmup: {name}, length={length}, bits={bits}")
                output[name] = {"chosen": plan.domain if plan else None,
                                "n_moduli": len(plan.moduli) if plan else None, "samples_ns": []}
            active = [name for name in benches if "samples_ns" in output[name]]
            for counter in range(REPEATS):
                order = active[counter % len(active):] + active[:counter % len(active)]
                for name in order:
                    t0 = perf_counter_ns()
                    value, plan = benches[name]()
                    elapsed = perf_counter_ns() - t0
                    if value != exact or (plan and plan.domain != output[name]["chosen"]):
                        raise RuntimeError(f"wrong sample: {name}, length={length}, bits={bits}")
                    output[name]["samples_ns"].append(elapsed)
            for record in output.values():
                if "samples_ns" in record:
                    record["median_ns"] = median(record["samples_ns"])
            print(json.dumps({"length": length, "operand_bits": bits,
                              "preflight_bound_bits": bound.bit_length(), "exact_result_bits": exact.bit_length(),
                              "input_sha256": hashlib.sha256(repr((a, b)).encode()).hexdigest(),
                              "output_sha256": hashlib.sha256(str(exact).encode()).hexdigest(),
                              "methods": output}, separators=(",", ":")))


if __name__ == "__main__":
    main()
