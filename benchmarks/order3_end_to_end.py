"""Paired end-to-end restriction benchmark; run at repository root.

Run: python benchmarks/order3_end_to_end.py
Synthetic development fixtures, not independent holdout. Uses only Python.
"""
import json
import platform
import random
import statistics
import sys
from pathlib import Path
from fractions import Fraction
from itertools import product
from time import perf_counter_ns

from order3_prefilter import BASE, _load

TARGET = (((0, 0, 0), 1), ((1, 1, 1), 1))
SHAPE = (2, 2, 2)
REPEATS = 13
SEEDS = (619, 797, 1087)


def fixtures():
    for prime in (None, 31):
        for seed in SEEDS:
            rng = random.Random(seed)
            a, b = [sorted(rng.sample(range(48), 2)) for _ in range(2)]
            count = 8 if prime else 18
            k0, k1 = sorted(rng.sample(range(64, 112), 2))
            if prime:
                # The finite field fixture uses one dense and one rank-one slice.
                entries = [((a[i], b[j], (k0, k1)[k]),
                            (2, 5)[k] + (1, 3)[k] * int(i == j == 0))
                           for i, j, k in product(range(2), repeat=3)]
            else:
                u = (Fraction(rng.randint(2, 5), 7), 1)
                v = (1, Fraction(rng.randint(2, 5), 11))
                entries = [((a[i], b[j], (k0, k1)[k]),
                            u[i] * u[j] * u[k] + v[i] * v[j] * v[k])
                           for i, j, k in product(range(2), repeat=3)]
            entries.extend(((255, 255, k), rng.randint(1, 10)) for k in range(count))
            yield f'{prime or "q"}-{seed}', (256,) * 3, tuple(sorted(entries)), prime


def dense_oracle(entries, maps, prime):
    """Output-coordinate-first exact dot products, independent of sparse scatter."""
    dictionary = tuple(dict(m) for m in maps)
    out = []
    for i, j, k in product(range(2), repeat=3):
        value = sum(v * dictionary[0].get((i, x), 0)
                    * dictionary[1].get((j, y), 0)
                    * dictionary[2].get((k, z), 0) for (x, y, z), v in entries)
        value = value % prime if prime else Fraction(value)
        if value:
            out.append(((i, j, k), value))
    return tuple(out)


def pipeline(search, verifier, shape, entries, prime):
    times = [perf_counter_ns()]
    result = search(shape, entries, prime=prime, candidate_budget=4096)
    times.append(perf_counter_ns())
    if result['status'] != 'found':
        return result['status'], (), ()
    payload = verifier.encode_sparse_restriction_json(
        shape, entries, SHAPE, TARGET, result['maps'], prime=prime)
    times.append(perf_counter_ns())
    # Public replay consumes the wire format and runs the sparse restriction.
    if not verifier.verify_sparse_json(payload):
        raise RuntimeError('wire replay rejected')
    times.append(perf_counter_ns())
    if dense_oracle(entries, result['maps'], prime) != TARGET:
        raise RuntimeError('independent exact execution disagrees')
    times.append(perf_counter_ns())
    return result['status'], payload, tuple(b - a for a, b in zip(times, times[1:]))


def main():
    sys.path.insert(0, str(Path('src').resolve()))
    before, after = _load()
    arms = (before.discover_order3_subrank2, after.discover_order3_subrank2)
    print(json.dumps({'baseline': BASE, 'python': platform.python_version(),
                      'platform': platform.platform(), 'repeats': REPEATS,
                      'phases': ['discover', 'encode_and_verify', 'decode_and_replay', 'oracle']}))
    for label, shape, entries, prime in fixtures():
        kwargs = (after, shape, entries, prime)
        expected = [pipeline(search, *kwargs) for search in arms]
        if [r[0] for r in expected] != ['found', 'found']:
            print(json.dumps({'case': label, 'unmatched': [r[0] for r in expected]}))
            continue
        if expected[0][1] != expected[1][1]:
            raise RuntimeError(f'unmatched certificates: {label}')
        samples = [[], []]
        for repeat in range(REPEATS):
            for arm in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                status, payload, elapsed = pipeline(arms[arm], *kwargs)
                if status != 'found' or payload != expected[arm][1]:
                    raise RuntimeError(f'nondeterministic certificate: {label}')
                samples[arm].append(elapsed)
        medians = [statistics.median(map(sum, arm)) for arm in samples]
        print(json.dumps({'case': label, 'end_to_end_median_ns': medians,
                          'baseline_over_candidate': medians[0] / medians[1],
                          'paired_phase_ns': samples}))


if __name__ == '__main__':
    main()
