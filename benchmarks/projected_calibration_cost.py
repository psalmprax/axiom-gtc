"""Compare a lighter calibration procedure on a separate synthetic workload."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import process_time_ns

from axiom_gtc import NativeEngine, ProjectionRouteProfile, select_projection_route
from projected_route_selection import MARGIN_BPS, REUSE, ROUTES, fixtures
from projected_sparse_plan import exact_oracle, indexed_pushdown, prepared

SEED = 80341369
FAMILIES = (
    (24, 5, 6, 'word'), (80, 20, 25, 'word'), (56, 1600, 15, 'word'),
    (80, 340, 11, 'word'), (42, 1000, 22, 'word'), (115, 170, 15, 'word'),
    (36, 200, 8, 'rational'), (44, 500, 17, 'overflow'), (12, 4, 1, 'word'),
)
CALIBRATIONS = (('full', 5, 6, 8), ('light', 2, 3, 3))


def calibrate(case, expected, scope, builders, spec):
    _, trials, width, repeats = spec
    start = process_time_ns()
    rows = {name: [] for name in ROUTES}
    frames = case[-1]
    for trial in range(trials):
        for name in ROUTES[trial%3:]+ROUTES[:trial%3]:
            t0 = process_time_ns()
            method, _ = builders[name](case)
            setup = process_time_ns()-t0
            samples = [time_calls(method, frames, expected, (i,)*repeats) for i in range(width)]
            rows[name].append((setup, samples))
    profiles = []
    for name in ROUTES:
        obs = rows[name]
        setups = [setup for setup, _ in obs]
        calls = [sample for _, batch in obs for sample in batch]
        profiles.append(ProjectionRouteProfile(name, scope, 'cpu',
                        (min(setups), max(setups)), (min(calls)//repeats, (max(calls)+repeats-1)//repeats)))
    return profiles, rows, process_time_ns()-start


def time_calls(method, frames, expected, order):
    start = process_time_ns()
    output = [method(*frames[i]) for i in order]
    elapsed = process_time_ns()-start
    if output != [expected[i] for i in order]:
        raise RuntimeError('exact projection disagrees with independent coordinate oracle')
    return elapsed


def compare(case, reverse, builders):
    name, *_, frames = case
    digest = sha256(repr(case).encode()).hexdigest()
    scope = sha256(repr((digest, platform.platform(), platform.python_version(),
                         'canonical-output-v1', ROUTES, 'matched-binary')).encode()).hexdigest()
    expected = [exact_oracle(case, *frame) for frame in frames]
    profiles, evidence, calibration_cpu = {}, {}, {}
    for spec in (reversed(CALIBRATIONS) if reverse else CALIBRATIONS):
        tag = spec[0]
        profiles[tag], evidence[tag], calibration_cpu[tag] = calibrate(
            case, expected, scope, builders, spec)
    holdout = []
    for calls in REUSE:
        decisions = {tag:select_projection_route(p, expected_calls=calls,
                                                 minimum_saving_bps=MARGIN_BPS).route
                     for tag, p in profiles.items()}
        costs = {name:[] for name in ROUTES}
        for trial in range(5):
            order = tuple(6+(j+trial)%6 for j in range(calls))
            for route in ROUTES[trial%3:]+ROUTES[:trial%3]:
                t0 = process_time_ns()
                method, _ = builders[route](case)
                setup = process_time_ns()-t0
                costs[route].append(setup + time_calls(method, frames, expected, order))
        meds = {route:median(samples) for route,samples in costs.items()}
        ratios = {tag:meds[choice or 'indexed']/meds['indexed']
                  for tag,choice in decisions.items()}
        holdout.append(dict(calls=calls,decisions=decisions,cost_vs_indexed=ratios,cpu_ns=costs))
    return dict(case=name, fixture_sha256=digest, observations=evidence,
                calibration_cpu_ns=calibration_cpu, holdout=holdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    args = parser.parse_args()
    engine = NativeEngine(args.native)
    if engine._projected_terms_i64 is None:
        raise RuntimeError('native packed projection symbol required for this comparison')
    builders = {'indexed': indexed_pushdown,
                'packed_python': lambda c: prepared(c, True, direct=True),
                'packed_native': lambda c: prepared(c, True, engine, direct=True)}
    print(json.dumps(dict(seed=SEED, reuse=REUSE, calibrations=CALIBRATIONS, margin_bps=MARGIN_BPS,
                          python=platform.python_version(), machine=platform.machine(),
                          library_sha256=sha256(args.native.read_bytes()).hexdigest())))
    for index,(case, _) in enumerate(fixtures(seed=SEED, families=FAMILIES)):
        print(json.dumps(compare(case, not bool(index%2), builders),separators=(',',':')))


if __name__ == '__main__':
    main()
