"""Compare exact legacy search plus a support heuristic with the prefilter.

Run with full Git history: python benchmarks/order3_support_baseline.py
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

from order3_end_to_end import REPEATS, SHAPE, fixtures, pipeline
from order3_prefilter import _load


def trim_then_search(search):
    def comparator(shape, entries, **kwargs):
        support = Counter(k for (_, _, k), _ in entries)
        core = tuple((index, value) for index, value in entries if support[index[2]] > 1)
        if core and len(core) < len(entries):
            result = search(shape, core, **kwargs)
            if result['status'] == 'found':
                return result
        return search(shape, entries, **kwargs)
    return comparator


def main():
    sys.path.insert(0, str(Path('src').resolve()))
    before, after = _load()
    reference = trim_then_search(before.discover_order3_subrank2)
    arms = (reference, after.discover_order3_subrank2)
    for name, shape, entries, prime in fixtures():
        # Include input conversion and ownership of the canonical sparse tuple.
        raw = tuple((list(index), str(value)) for index, value in entries)
        digest = hashlib.sha256(json.dumps(
            [shape, prime, raw], separators=(',', ':')).encode()).hexdigest()
        samples = [[], []]
        expected = None
        for rep in range(REPEATS):
            for i in ((0, 1) if rep % 2 == 0 else (1, 0)):
                t0 = perf_counter_ns()
                from_value = int if prime else Fraction
                prepared = tuple((tuple(index), from_value(value)) for index, value in raw)
                setup = perf_counter_ns() - t0
                state, payload, elapsed = pipeline(arms[i], after, shape, prepared, prime)
                if state != 'found':
                    raise RuntimeError(f'unmatched result: {name} arm {i}')
                if expected is None:
                    expected = payload
                if payload != expected:
                    raise RuntimeError(f'unmatched wire certificate: {name} arm {i}')
                samples[i].append((setup, *elapsed))
        falsified = json.loads(expected)
        falsified['target'] = []
        if after.verify_sparse_json(json.dumps(falsified).encode()):
            raise RuntimeError(f'negative wire control accepted: {name}')
        if after.verify_sparse_restriction(shape, entries, SHAPE, (),
                                           after.discover_order3_subrank2(
                                               shape, entries, prime=prime, candidate_budget=4096)['maps'],
                                           prime=prime):
            raise RuntimeError(f'negative direct control accepted: {name}')
        times = [statistics.median(map(sum, arm)) for arm in samples]
        print(json.dumps({'case': name, 'input_sha256': digest,
                          'negative_controls_rejected': 2, 'medians_ns': times,
                          'baseline_over_candidate': times[0] / times[1],
                          'samples_ns': samples}))


if __name__ == '__main__':
    main()
