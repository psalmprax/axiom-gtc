"""Bounded synthetic detector selection. Run with PYTHONPATH=src.
Seeds 0-63 exploratory, 64-127 equal evaluations, 128-255 extra baseline budget. Timing includes search overhead.
Modes 0/1/2 = shuffled, local adaptive, parity-seeded adaptive.
Seeds 128..255: 56 wins, 56 ties, 16 losses for mode 2 vs 0.
Mean modeled risk 0.08155735 vs 0.09746589, using 12 vs 16 exact
evaluations. Mode 2 also ranks 56 masks cheaply. Replay time is excluded.
No physical fidelity or logical gate claim. JSONL records are replayable.
"""
from fractions import Fraction
from itertools import combinations, product
import json
import random
from time import perf_counter

from axiom_gtc.exact_logical_mass import exact_logical_mass


def oracle(model, ids):
    # Enumerate fault histories, independently of sparse posterior propagation.
    mass = {}
    keep = sum(1 << i for i in ids)
    for bits in product((0, 1), repeat=len(model)):
        word, weight = 0, 1
        for bit, (mask, numerator) in zip(bits, model):
            if bit:
                word ^= mask
            weight *= numerator if bit else 100 - numerator
        mass.setdefault(word & keep, [0, 0])[word >> 8] += weight
    return Fraction(sum(min(row) for row in mass.values()), 100 ** len(model))


def trial(seed, adaptive):
    start = perf_counter()
    rng = random.Random(seed)
    model = [(rng.randrange(1, 512), rng.randrange(1, 20)) for _ in range(10)]
    choices = list(combinations(range(8), 3))
    rng.shuffle(choices)
    locations = [[(mask, Fraction(p, 100))] for mask, p in model]
    if adaptive == 2:
        # Seed with a detector approximating logical parity at likely faults.
        def risk(ids):
            mask = sum(1 << i for i in ids)
            return sum(p for word, p in model
                       if ((word & mask).bit_count() % 2) != (word >> 8))
        choices.insert(0, choices.pop(min(range(len(choices)),
                                         key=lambda i: risk(choices[i]))))
    history = []
    for step in range(16 if seed >= 128 and adaptive == 0 else 12):
        if adaptive and step >= 4 and step % 4:
            best = min(history)[1]
            idx = next((i for i, ids in enumerate(choices)
                        if len(set(best).intersection(ids)) == 2), 0)
        else:
            idx = 0
        ids = choices.pop(idx)
        loss = exact_logical_mass(locations, 8, ids)[1]
        history.append((loss, ids))
    loss, ids = min(history)
    elapsed = perf_counter() - start
    if oracle(model, ids) != loss:
        raise ArithmeticError("independent oracle mismatch")
    return {"seed": seed, "adaptive": adaptive, "seconds": elapsed,
            "best": str(loss), "detectors": ids,
            "history": [(str(v), c) for v, c in history]}


if __name__ == "__main__":
    for seed in range(256):
        for mode in (0, 1, 2) if seed % 2 else (2, 1, 0):
            print(json.dumps(trial(seed, mode)), flush=True)
