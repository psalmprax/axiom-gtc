"""Reproduce the paired Python-only sparse order-three prefilter comparison.

Run from repository root: python benchmarks/order3_prefilter.py
Prints JSON lines: one metadata record and raw paired samples.
"""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import platform
import subprocess
import sys
import types
from time import perf_counter_ns

BASE = '9ece84f885be34d18bfbe42e7a3158c8a2a181fb'
MODULE = 'src/axiom_gtc/sparse_certificates.py'
REPETITIONS = 21
BATCH = 5


def _load():
    import axiom_gtc.sparse_certificates as candidate
    base = types.ModuleType('axiom_gtc._baseline_sparse_certificates')
    exec(compile(subprocess.check_output(['git', 'show', f'{BASE}:{MODULE}']),
                 f'{BASE}:{MODULE}', 'exec'), base.__dict__)
    return base, candidate


def fixtures():
    hi = 10**9 - 1
    logical_shape = (hi + 1,) * 3
    target = (((0, 0, 0), 1), ((1, 1, 1), 1))
    u, v = (Fraction(2, 3), 1), (1, Fraction(3, 5))
    qvalues = tuple((ix, u[ix[0]]*u[ix[1]]*u[ix[2]] + v[ix[0]]*v[ix[1]]*v[ix[2]])
                    for ix in product(range(2), repeat=3))
    fvalues = tuple(((i, j, k), (2, 5)[k] + (1, 3)[k] * int(i == j == 0))
                    for i, j, k in product(range(2), repeat=3))
    for label, prime, values in [('q', None, qvalues), ('fp31', 31, fvalues)]:
        yield f'{label}_dense_block', (2, 2, 2), values, prime, target
        unrelated_count = 32 if prime is None else 8
        sparse = tuple(
            ((i, j, k + unrelated_count), value) for (i, j, k), value in values
        ) + tuple(((hi, hi, k), 1) for k in range(unrelated_count))
        yield f'{label}_hypersparse', logical_shape, sparse, prime, target


def main():
    sys.path.insert(0, str(Path('src').resolve()))
    base, candidate = _load()
    timing = [base.discover_order3_subrank2, candidate.discover_order3_subrank2]
    print(json.dumps({'baseline': BASE, 'batch': BATCH, 'repeats': REPETITIONS,
                      'platform': platform.platform(), 'python': platform.python_version()}))
    for name, shape, entries, prime, target in fixtures():
        kwargs = {'prime': prime, 'candidate_budget': 4096}
        reference, current = [f(shape, entries, **kwargs) for f in timing]
        if (reference['status'] != 'found' or current['status'] != 'found'
                or reference['maps'] != current['maps'] or not candidate.verify_sparse_restriction(
                    shape, entries, (2, 2, 2), target, current['maps'], prime=prime)):
            raise RuntimeError(f'unmatched or invalid certificate for {name}')
        first_visit = [reference['examined'], current['examined']]
        for repeat in range(REPETITIONS):
            for arm in (range(2) if repeat % 2 == 0 else (1, 0)):
                function = timing[arm]
                start = perf_counter_ns()
                for _ in range(BATCH):
                    result = function(shape, entries, **kwargs)
                elapsed = perf_counter_ns() - start
                if result != (reference, current)[arm]:
                    raise RuntimeError(f'nondeterministic result for {name}')
                print(json.dumps({'case': name, 'arm': ('before', 'after')[arm],
                                  'repeat': repeat, 'ns_per_call': elapsed/BATCH,
                                  'examined': first_visit[arm], 'work': result['work']}))


if __name__ == '__main__':
    main()
