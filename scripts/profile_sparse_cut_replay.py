"""Public development profile, not a held-out benchmark.

Run from a checkout: PYTHONPATH=src python scripts/profile_sparse_cut_replay.py
Record the checkout commit separately. Do not select or tune cases after seeing
results. A changed case list is a new protocol, not a repeat of this one.
Linux ru_maxrss measures the entire child's high-water RSS (KiB), including
interpreter, imports and fixture generation; it is not replay-only allocation.
CPU and elapsed counters bracket only verification. Work descriptors below
describe inputs, not executed primitive counts or a conversion to time.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time

from axiom_gtc.sparse_certificates import verify_sparse_json

# Protocol v1, immutable public synthetic development manifest:
# (name, legs, per-factor radix, factor count, exact fractional residual).
CASES = (
    ("small", 2, 4, 1, False),
    ("rational", 4, 8, 2, True),
    ("hypersparse-rational", 6, 8, 3, True),
)


DIGESTS = {
    "small": "079cbaa03e60c554335060556b7aaac84676501868dbb1928f3e2dd514cff8d9",
    "rational": "5ce6931c6e5f5892e22f761cc66fbbd532590eef5c9df4825a8ca7af20e657cc",
    "hypersparse-rational": "5967e06a1973808e97b003ba9f170b184163c76db603d5d371fcf14e60c72d5f",
}


# Golden claims from the finite bound on the frozen inputs. For residual
# cases, s=1/4 and the dyadic log ceiling is 169/256, so the lower
# multiplier is (3/4)*(3 - 169/256)/4 = 1797/4096.
EXPECTED_BOUNDS = {
    "small": (Fraction(0), 4),
    "rational": (Fraction(169, 256), 29),
    "hypersparse-rational": (Fraction(169, 256), 225),
}


def fixture(case):
    name, legs, radix, count, residual = case
    rank = radix ** count
    z = [[[i] * legs, 1] for i in range(rank)]
    e = []
    if residual:
        z[0][1] = [1, 2]
        e = [[[0] * legs, [1, 2]]]
    obj = dict(version=1, kind="sparse_shared_index_cut_bound", prime=None,
               legs=legs, factors=[[list(range(legs)), radix]] * count,
               cut=list(range(0, legs, 2)), b=int(residual), q=3,
               epsilon=[1, 2] if residual else 0, z=z, g=[], e=e)
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")
    return payload, rank


def sample(case):
    payload, rank = fixture(case)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DIGESTS[case[0]]:
        raise AssertionError("development fixture changed")
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    result = verify_sparse_json(payload)
    cpu = time.process_time_ns() - cpu_start
    wall = time.perf_counter_ns() - wall_start
    log_upper, rank_lower = EXPECTED_BOUNDS[case[0]]
    expected = dict(source_rank=rank, log_upper=log_upper,
                    rank_lower=rank_lower, observed_rank=rank)
    if result != expected:
        raise AssertionError(f"unexpected exact cut-bound result: {result!r}")
    return dict(case=case[0], payload_sha256=digest,
                payload_bytes=len(payload), inferred_source_entries=rank,
                residual_entries=int(case[4]), rank=rank, rank_lower=rank_lower,
                log_upper=[log_upper.numerator, log_upper.denominator], cpu_ns=cpu,
                wall_ns=wall, child_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--child-case", type=int, choices=range(len(CASES)))
    args = parser.parse_args()
    if sys.platform != "linux" or not 1 <= args.repeats <= 30:
        parser.error("Linux is required; repeats must be between 1 and 30")
    if args.child_case is not None:
        print(json.dumps(sample(CASES[args.child_case]), sort_keys=True))
        return
    rows = []
    for repeat in range(args.repeats):
        for index in range(len(CASES)):
            proc = subprocess.run(
                [sys.executable, __file__, "--child-case", str(index)],
                check=True, capture_output=True, text=True, timeout=30)
            rows.append(dict(repeat=repeat, **json.loads(proc.stdout)))
    print(json.dumps(dict(protocol="shared-index-cut-development-v1",
                          platform=platform.platform(), python=sys.version,
                          manifest=CASES, samples=rows), sort_keys=True))


if __name__ == "__main__":
    main()
