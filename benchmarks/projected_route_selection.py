"""Compare a profile-driven recommendation to held-out end-to-end CPU cost."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import process_time_ns

from axiom_gtc import NativeEngine, ProjectionRouteProfile, select_projection_route
from projected_sparse_plan import exact_oracle, indexed_pushdown, prepared

SEED = 40441877
# Fixed before measurements: size, requested coordinates, support per row/col, arithmetic.
FAMILIES = (
    (36, 6, 9, 'word'), (50, 25, 11, 'word'), (60, 1100, 12, 'word'),
    (100, 220, 8, 'word'), (28, 650, 20, 'word'), (100, 20, 32, 'word'),
    (40, 350, 8, 'rational'), (32, 500, 18, 'overflow'), (8, 2, 1, 'word'),
)
REUSE = (1, 8, 32, 96)
TRIALS = 5
ROUTES = ('indexed', 'packed_python', 'packed_native')
MARGIN_BPS = 500


def fixtures(*, seed=SEED, families=FAMILIES):
    rng = Random(seed)
    for n, demand, support, domain in families:
        las, ras = (n, 48), (48, n)
        left = tuple((i, k) for i in range(n) for k in sorted(rng.sample(range(48), support)))
        right = tuple(sorted((k, j) for j in range(n) for k in rng.sample(range(48), support)))
        query = tuple(sorted(rng.sample([(i, j) for i in range(n) for j in range(n)], demand)))

        def value():
            x = rng.randrange(-17, 18)
            if domain == 'rational':
                return Fraction(x, rng.randint(2, 19))
            return x*(1 << 60) if domain == 'overflow' else x

        frames = tuple((tuple(value() for _ in left), tuple(value() for _ in right))
                       for _ in range(12))
        yield ((f'{n}-{demand}-{support}-{domain}', las, ras, left, right, query, frames), domain)


def time_calls(method, data, expected, order):
    # Check every batch's results, outside the timer. Both arms build the same
    # list of immutable results; timer includes B x call and list overhead.
    start = process_time_ns()
    actual = [method(*data[k]) for k in order]
    elapsed = process_time_ns()-start
    if actual != [expected[k] for k in order]:
        raise RuntimeError('exact projection disagrees with independent coordinate oracle')
    return elapsed


def run_case(case, domain, engine):
    name, *_, frames = case
    digest = sha256(repr(case).encode()).hexdigest()
    scope = sha256(repr((digest, platform.platform(), platform.python_version(),
                         'canonical-output-v1', ROUTES, engine._lib._name)).encode()).hexdigest()
    expected = [exact_oracle(case, *frame) for frame in frames]
    builders = {'indexed': indexed_pushdown,
                'packed_python': lambda c: prepared(c, True, direct=True),
                'packed_native': lambda c: prepared(c, True, engine, direct=True)}
    observations = {k: [] for k in ROUTES}
    profiles = []
    for trial in range(TRIALS):
        for k in ROUTES[trial%3:]+ROUTES[:trial%3]:
            start = process_time_ns()
            method, _ = builders[k](case)
            setup_ns = process_time_ns()-start
            per_frame = [time_calls(method, frames, expected, (frame,)*8) for frame in range(6)]
            observations[k].append([setup_ns, per_frame])
    for k in ROUTES:
        obs = observations[k]
        setups = [setup for setup, _ in obs]
        calls = [t for _, batch in obs for t in batch]
        profiles.append(ProjectionRouteProfile(k, scope, 'cpu',
                        (min(setups), max(setups)), (min(calls)//8, (max(calls)+7)//8)))

    holdout = []
    for reuse in REUSE:
        selection = select_projection_route(profiles, expected_calls=reuse,
                                            minimum_saving_bps=MARGIN_BPS)
        costs = {k: [] for k in ROUTES}
        for trial in range(TRIALS):
            order = tuple(6+(j+trial)%6 for j in range(reuse))
            for k in ROUTES[trial%3:]+ROUTES[:trial%3]:
                start = process_time_ns()
                method, _ = builders[k](case)
                setup = process_time_ns()-start
                costs[k].append(setup + time_calls(method, frames, expected, order))
        medians = {k:median(t) for k,t in costs.items()}
        picked = selection.route or 'indexed'
        holdout.append(dict(calls=reuse, choice=selection.route, reason=selection.reason,
                            modeled=selection.eligible_totals_ns, cpu_ns=costs,
                            regret_vs_fastest=medians[picked]/min(medians.values()),
                            cost_vs_indexed=medians[picked]/medians['indexed']))
    return dict(case=name, domain=domain, fixture_sha256=digest, observations=observations,
                scope=scope, holdout=holdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', required=True, type=Path)
    args = parser.parse_args()
    engine = NativeEngine(args.native)
    if engine._projected_terms_i64 is None:
        raise RuntimeError('native packed projection symbol required for this comparison')
    print(json.dumps(dict(seed=SEED, trials=TRIALS, reuse=REUSE, margin_bps=MARGIN_BPS,
                          python=platform.python_version(), machine=platform.machine())))
    for case, domain in fixtures():
        print(json.dumps(run_case(case, domain, engine), separators=(',',':')))


if __name__ == '__main__':
    main()
