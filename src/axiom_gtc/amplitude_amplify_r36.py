"""Coherent two-orbit amplitude amplification and a structured CNOT-program oracle.

Research only. The oracle phases and diffusion are those of ordinary amplitude
amplification. Compact simulation is exact in the two-dimensional invariant
subspace, but acquiring the marked probability and sampling the orbits can be
as hard as classical search. No hardware acceleration is implied.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math
import random

import numpy as np


def _check_state(state, marked):
    state = np.asarray(state, dtype=np.complex128)
    marked = np.asarray(marked)
    if state.ndim != 1 or not state.size or marked.shape != state.shape or marked.dtype != np.bool_:
        raise ValueError("state and Boolean mark mask must be nonempty vectors of equal shape")
    if not np.all(np.isfinite(state)) or not np.isclose(np.vdot(state, state).real, 1, atol=1e-12, rtol=0):
        raise ValueError("state must be finite and normalized")
    return state, marked


def _check_iterations(k):
    if type(k) is not int or k < 0:
        raise ValueError("iteration count must be a nonnegative integer")


def dense_amplify(initial, marked, k):
    """Apply k coherent oracle+diffusion steps, without intermediate measurement."""
    initial, marked = _check_state(initial, marked)
    _check_iterations(k)
    state = initial.copy()
    for _ in range(k):
        state[marked] *= -1                     # phase oracle I - 2 P_good
        state = 2 * np.vdot(initial, state) * initial - state  # 2|s><s|-I
    return state


def orbit_coefficients(p, k):
    """Signed coefficients of normalized good/bad initial projections.

    In (good,bad) coordinates, G is [[cos2θ,sin2θ],[-sin2θ,cos2θ]];
    |s> = (sinθ,cosθ), θ=asin(sqrt(p)). Complex relative phases inside each
    orbit are unchanged. The all-marked case carries the (-1)**k phase.
    """
    _check_iterations(k)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("marked mass must be in [0,1]")
    if p == 0:
        return 0.0, 1.0
    if p == 1:
        return float((-1)**k), 0.0
    # atan2 handles both endpoint limits more stably than asin(sqrt(p)).
    theta = math.atan2(math.sqrt(p), math.sqrt(1-p))
    angle = (2*k+1)*theta
    return math.sin(angle), math.cos(angle)


def orbit_amplify(initial, marked, k):
    """Materialize the signed orbit state for dense independent verification."""
    initial, marked = _check_state(initial, marked)
    pg = float(np.sum(np.abs(initial[marked])**2))
    pb = float(np.sum(np.abs(initial[~marked])**2))
    p = pg / (pg + pb)
    g, b = orbit_coefficients(p, k)
    result = np.zeros_like(initial)
    if pg:
        result[marked] = g * initial[marked] / math.sqrt(pg)
    if pb:
        result[~marked] = b * initial[~marked] / math.sqrt(pb)
    return result


def all_gates(wires):
    if type(wires) is not int or wires < 2:
        raise ValueError("at least two wires required")
    return tuple((control, target) for control in range(wires) for target in range(wires) if control != target)


def identity(wires):
    return tuple(1 << i for i in range(wires))


def transition(rows, gate):
    """Left-compose one CNOT on row-mask matrix."""
    control, target = gate
    result = list(rows)
    result[target] ^= result[control]
    return tuple(result)


def circuit_rows(wires, gates, word):
    rows = identity(wires)
    for i in word:
        rows = transition(rows, gates[i])
    return rows


def independent_rows(wires, gates, word):
    """Independent column-wise truth-table basis propagation (not row update)."""
    columns = []
    for wire in range(wires):
        value = 1 << wire
        for i in word:
            c, t = gates[i]
            value ^= ((value >> c) & 1) << t
        columns.append(value)
    return tuple(sum(((v >> row) & 1) << col for col, v in enumerate(columns))
                 for row in range(wires))


def encode_word(word, radix):
    n = 0
    for i in word:
        n = n*radix + i
    return n


def decode_word(index, radix, length):
    if type(index) is not int or not 0 <= index < radix**length:
        raise ValueError("candidate index outside family")
    word = [0]*length
    for d in range(length-1, -1, -1):
        index, word[d] = divmod(index, radix)
    return tuple(word)


def _weighted_choice(weights, rng):
    n = rng.randrange(sum(weights))
    for i, weight in enumerate(weights):
        if n < weight:
            return i
        n -= weight
    raise AssertionError("invalid weighted branch")


@dataclass(frozen=True)
class SearchFamily:
    wires: int
    gates: tuple
    weights: tuple
    target: tuple

    def __post_init__(self):
        if type(self.wires) is not int or self.wires < 2:
            raise ValueError("invalid wire count")
        admitted = set(all_gates(self.wires))
        if not self.gates or len(set(self.gates)) != len(self.gates) or any(g not in admitted for g in self.gates):
            raise ValueError("invalid gate alphabet")
        if not self.weights or any(len(row) != len(self.gates) or any(type(w) is not int or w <= 0 for w in row)
                                   for row in self.weights):
            raise ValueError("positive integer weight for every gate and depth required")
        if len(self.target) != self.wires or any(type(x) is not int or not 0 <= x < (1 << self.wires) for x in self.target):
            raise ValueError("target must be binary-linear row masks")

    @property
    def length(self):
        return len(self.weights)

    @property
    def candidates(self):
        return len(self.gates)**self.length

    @property
    def denominator(self):
        return math.prod(map(sum, self.weights))

    @property
    def minimum_prior(self):
        return Fraction(math.prod(map(min, self.weights)), self.denominator)

    def verify(self, word):
        if len(word) != self.length or any(type(i) is not int or not 0 <= i < len(self.gates) for i in word):
            return False
        return independent_rows(self.wires, self.gates, word) == self.target

    def sample_prior(self, rng):
        return tuple(_weighted_choice(row, rng) for row in self.weights)

    def dense_oracle(self, *, candidate_cap=500_000, phases=True):
        """Construct phase mask by exact candidate enumeration, charging all predicates."""
        if self.candidates > candidate_cap:
            raise ValueError("dense candidate cap exceeded")
        base = len(self.gates)
        probs = np.ones(1)
        for row in self.weights:
            probs = np.kron(probs, np.array(row)/sum(row))
        state = np.sqrt(probs).astype(np.complex128)
        if phases:
            # Arbitrary nonconstant phase: not used by the search predicate.
            i = np.arange(self.candidates, dtype=np.int64)
            state *= np.exp(2j*np.pi*((i*i+3*i+7) % 97)/97)
        mask = np.fromiter((circuit_rows(self.wires, self.gates, word) == self.target
                            for word in product(range(base), repeat=self.length)),
                           count=self.candidates, dtype=np.bool_)
        return state, mask


class ExactOrbitTable:
    """Backward count and weighted-marked-mass DP over reversible linear states.

    Each entry stores (number of marked suffixes, integer marked suffix mass).
    CNOTs are involutions, so prepending a gate is the same row operation on
    the successor. This is a classical algorithm and direct classical witness
    generator, not a cheap quantum black-box oracle.
    """
    def __init__(self, family, *, state_cap=2_000_000):
        self.family = family
        self.layers = [{} for _ in range(family.length+1)]
        self.layers[-1][family.target] = (1,1)
        self.suffix_total = [1]*(family.length+1)
        self.transitions = 0
        self.states = 1
        for depth in range(family.length-1, -1, -1):
            weights = family.weights[depth]
            self.suffix_total[depth] = sum(weights)*self.suffix_total[depth+1]
            layer = self.layers[depth]
            for successor, (count, mass) in self.layers[depth+1].items():
                for gate, weight in zip(family.gates, weights):
                    predecessor = transition(successor, gate)
                    c, m = layer.get(predecessor, (0,0))
                    layer[predecessor] = (c+count, m+weight*mass)
                    self.transitions += 1
                    if self.states+len(layer) > state_cap:
                        raise ValueError("orbit table state cap exceeded")
            self.states += len(layer)
        self.count, self.mass = self.layers[0].get(identity(family.wires),(0,0))

    @property
    def probability(self):
        return Fraction(self.mass,self.family.denominator)

    def sample(self, marked, rng):
        """Sample prior conditioned on good/bad orbit, without enumerating words."""
        if type(marked) is not bool:
            raise ValueError("Boolean orbit required")
        if (marked and self.mass == 0) or (not marked and self.mass == self.family.denominator):
            raise ValueError("requested empty orbit")
        state = identity(self.family.wires)
        word = []
        for d, weights in enumerate(self.family.weights):
            nexts = [transition(state,g) for g in self.family.gates]
            masses = [self.layers[d+1].get(s,(0,0))[1] for s in nexts]
            branch = [w*(m if marked else self.suffix_total[d+1]-m)
                      for w,m in zip(weights,masses)]
            choice = _weighted_choice(branch,rng)
            word.append(choice)
            state = nexts[choice]
        out = tuple(word)
        if self.family.verify(out) != marked:
            raise AssertionError("conditional sample is not in requested orbit")
        return out

    def measure(self, k, rng):
        good,_ = orbit_coefficients(float(self.probability),k)
        return self.sample(rng.random() < good*good, rng)


def dense_measure(initial, marked, k, family, rng):
    """Measure the fully coherent state after k phase-oracle applications."""
    state = dense_amplify(initial, marked, k)
    cdf = np.cumsum(np.abs(state)**2)
    index = min(int(np.searchsorted(cdf, rng.random()*cdf[-1], side="right")),len(state)-1)
    return decode_word(index,len(family.gates),family.length)


def unknown_fraction_search(family, measure, seed, *, max_rounds=24, growth=1.2, query_budget=None):
    """Randomized Grover iteration schedule without marked count/probability.

    'measure(k, rng)' prepares the same original state, performs k coherent
    iterations, and measures one candidate. A separate exact predicate verifies
    each measured candidate. max_rounds bounds failure: None is inconclusive,
    not a proof of absence. Query counts exclude the explicitly charged
    classical oracle/table construction cost.
    """
    if type(max_rounds) is not int or max_rounds < 1 or not math.isfinite(growth) or growth <= 1:
        raise ValueError("invalid search schedule")
    if query_budget is not None and (type(query_budget) is not int or query_budget < 1):
        raise ValueError("positive query budget required")
    rng = random.Random(seed)
    q = family.minimum_prior
    cap = math.isqrt(q.denominator//q.numerator)
    cap += cap*cap*q.numerator < q.denominator
    m = 1.0
    phase_queries=0
    rounds=[]
    for _ in range(max_rounds):
        limit=min(math.ceil(m),cap)
        if query_budget is not None:
            remaining=query_budget-phase_queries-len(rounds)
            if remaining<=0:
                break
            limit=min(limit,remaining)  # k+1 fits including the verification
        k=rng.randrange(limit)
        word=measure(k,rng)
        phase_queries += k
        rounds.append(k)
        if family.verify(word):
            return {"word":word,"success":True,"phase_queries":phase_queries,"checks":len(rounds),"rounds":rounds}
        m=min(m*growth,cap)
    return {"word":None,"success":False,"phase_queries":phase_queries,"checks":len(rounds),"rounds":rounds}


def classical_random(family, seed, query_budget):
    """Matched-budget iid weighted candidate search, with actual verifier."""
    rng = random.Random(seed)
    for q in range(1,query_budget+1):
        word=family.sample_prior(rng)
        if family.verify(word):
            return {"success":True,"queries":q,"word":word}
    return {"success":False,"queries":query_budget,"word":None}


def classical_first(family, *, candidate_cap=500_000):
    """Deterministic lexicographic first-witness baseline, cap explicit."""
    if family.candidates > candidate_cap:
        raise ValueError("enumeration candidate cap exceeded")
    for q, word in enumerate(product(range(len(family.gates)),repeat=family.length),1):
        if family.verify(word):
            return {"word":word,"queries":q}
    return {"word":None,"queries":family.candidates}
