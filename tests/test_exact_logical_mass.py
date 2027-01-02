from fractions import Fraction as F
from itertools import product
from random import Random

import pytest

from axiom_gtc.exact_logical_mass import exact_logical_mass, ExactMassBudgetExceeded
from axiom_gtc.qwp_signed_posterior import IncrementalWalsh


def oracle(locs, n, selected=None):
    """Independent exhaustive event path enumeration (no prefix aggregation)."""
    ids = list(range(n)) if selected is None else selected
    table = {}
    events = [list(loc) + [(0, 1 - sum(p for _, p in loc))] for loc in locs]
    for event in product(*events):
        mass = F(1)
        full = 0
        for mask, p in event:
            full ^= mask
            mass *= p
        if not mass:
            continue
        s = sum((1 << j) for j, q in enumerate(ids) if full & (1 << q))
        logical = (full >> n) & 1
        table[(s, logical)] = table.get((s, logical), F()) + mass
    assert sum(table.values()) == 1
    # Unlike the production routine, evaluate both possible deterministic
    # decisions separately on the event paths, choosing the lesser loss.
    outcomes = {
        s: [table.get((s, 1), F()), table.get((s, 0), F())]
        for s, _ in table
    }
    return {s: int(v[1] < v[0]) for s, v in outcomes.items()}, sum(min(v) for v in outcomes.values())


def test_cancellation_and_quantization():
    p = F(1, 10**23)
    faults = [[(1, p)]]
    engine = IncrementalWalsh(0, faults)
    assert engine.decision()[1] == 0  # Old *numerical* estimate, not a certificate.
    assert engine.exact_decision() == ({0: 0}, p)
    assert exact_logical_mass(faults * 2, 0)[1] == 2*p*(1-p)
    # Rare wrong-logical event only when two distinct faults yield same detector:
    # each single alternative produces a unique signature and is corrected.
    r = F(1, 10**46)
    locs = [[(1, p)], [(2, p)], [(7, r)]]
    assert exact_logical_mass(locs, 2) == oracle(locs, 2)
    assert exact_logical_mass(locs, 2)[1] > 0
    engine.patch([(faults[0], [(1, r)], 1)])
    assert engine.exact_decision() == ({0: 0}, r)
    assert exact_logical_mass([[(1, 1e-23)]], 0)[1] == F(1e-23)


def test_ties_nonpositive_character_and_projection():
    assert exact_logical_mass([[(1, F(1, 2))]], 0) == ({0: 0}, F(1, 2))
    assert exact_logical_mass([[(1, F(3, 4))]], 0) == ({0: 1}, F(1, 4))
    assert exact_logical_mass([[(1, 1)]], 0) == ({0: 1}, 0)
    p = F(1, 10**23)
    faults = [[(3, p)]]
    assert exact_logical_mass(faults, 1)[1] == 0
    assert exact_logical_mass(faults, 1, [])[1] == p
    # Explicit zero signatures and duplicate alternatives remain normalized.
    assert exact_logical_mass([[(0, F(1,4)), (1,p), (1,p)]], 0)[1] == 2*p


def test_independent_random_oracle():
    rng = Random(260103)
    for i in range(500):
        n = rng.randrange(5)
        locs = []
        for j in range(rng.randrange(6)):
            denominator = 10**23 if i % 2 else 13
            locs.append([(rng.randrange(1 << (n+1)), F(rng.randrange(4), denominator))
                         for _ in range(rng.randrange(4))])
        selected = rng.sample(range(n), rng.randrange(n+1))
        assert exact_logical_mass(locs, n, selected) == oracle(locs, n, selected)


@pytest.mark.parametrize("kwargs,locations", [
    ({"max_states": 1}, [[(1, F(1, 3))]]),
    ({"max_denominator_bits": 32}, [[(1, F(1, 10**23))]]),
    ({"max_denominator_bits": 8}, [[(1, F(1, 17))]] * 3),
    ({"max_updates": 2}, [[(1, F(1, 3))]] * 2),
    ({"max_locations": 1}, [[(1, F(1, 3))]] * 2),
])
def test_budget_refusal(kwargs, locations):
    with pytest.raises(ExactMassBudgetExceeded):
        exact_logical_mass(locations, 0, **kwargs)


@pytest.mark.parametrize("faults", [
    [[(2, F(1, 2))]], [[(1, F(-1, 2))]],
    [[(1, F(2, 3)), (0, F(2, 3))]],
    [[(1, float("nan"))]], [[(1, True)]],
])
def test_invalid_model(faults):
    with pytest.raises(ValueError):
        exact_logical_mass(faults, 0)
