"""Exact detector selection for the independent binary R21 toy model.

For each detector subset S, E[(-1)^(logical + parity(S))] is the
product of single-location expectations by independence. Walsh inversion
on three bits recovers signed conditional masses. Their L1 norm gives
the optimal binary classification advantage. This reuses 93 moments
across all 56 triples. No hardware performance claim.
"""
from fractions import Fraction
from itertools import combinations
from time import perf_counter
import json
import random

from benchmark_detector_search_r21 import oracle, trial


def portfolio(model):
    if not isinstance(model, (list, tuple)) or len(model) > 64:
        raise ValueError("model budget")
    for word, p in model:
        if type(word) is not int or type(p) is not int or not (0 <= word < 512 and 0 <= p <= 100):
            raise ValueError("invalid signature or percentage")
    total = 100 ** len(model)
    moments = {}
    for mask in range(256):
        if mask.bit_count() > 3:
            continue
        value = 1
        for word, p in model:
            value *= 100 - 2*p if (word & (256 | mask)).bit_count() & 1 else 100
        moments[mask] = value
    losses = {}
    for ids in combinations(range(8), 3):
        a, b, c = (1 << i for i in ids)
        row = [moments[m] for m in (0, a, b, a+b, c, a+c, b+c, a+b+c)]
        for step in (1, 2, 4):
            for i in range(8):
                if not i & step:
                    x, y = row[i], row[i+step]
                    row[i], row[i+step] = x+y, x-y
        gap = 8*total - sum(map(abs, row))
        if gap < 0 or gap % 16:
            raise ArithmeticError("invalid signed mass")
        losses[ids] = Fraction(gap // 16, total)
    return losses


def run(seed):
    start = perf_counter()
    rng = random.Random(seed)
    model = [(rng.randrange(1, 512), rng.randrange(1, 20)) for _ in range(10)]
    losses = portfolio(model)
    loss, ids = min((v, k) for k, v in losses.items())
    elapsed = perf_counter() - start
    if loss != oracle(model, ids):
        raise ArithmeticError("winner mismatch")
    if seed % 16 == 0:
        for triple, risk in losses.items():
            if oracle(model, triple) != risk:
                raise ArithmeticError("portfolio mismatch")
    baseline = trial(seed, 2)
    if loss > Fraction(baseline["best"]):
        raise ArithmeticError("incumbent regression")
    return dict(seed=seed, ids=ids, risk=str(loss), baseline=baseline["best"],
                seconds=elapsed, baseline_seconds=baseline["seconds"])


if __name__ == "__main__":
    import sys
    shard = int(sys.argv[1])
    if shard not in (0, 1):
        raise ValueError("shard")
    for index in range(256+shard, 512, 2):
        print(json.dumps(run(index)), flush=True)
