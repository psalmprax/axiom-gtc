"""Deterministic independent small-domain oracles for the R14 research APIs."""
from fractions import Fraction as F
import random

import numpy as np
import pytest
from axiom_gtc.qwp_quantum_processor import compile_gates, execute
from axiom_gtc.qwp_signed_posterior import IncrementalWalsh

H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
ONE = {'H': H, 'X': np.array([[0, 1], [1, 0]], complex),
       'Z': np.diag([1, -1]), 'S': np.diag([1, 1j]), 'SDG': np.diag([1, -1j]),
       'T': np.diag([1, np.exp(1j * np.pi / 4)]),
       'TDG': np.diag([1, np.exp(-1j * np.pi / 4)])}
CX = np.eye(4, dtype=complex)
CX[[2, 3]] = CX[[3, 2]]
TWO = {'CX': CX, 'CZ': np.diag([1, 1, 1, -1])}


def dense(n, gates):
    state = np.zeros(2**n, complex)
    state[0] = 1
    for op, *qs in gates:
        matrix = (ONE if len(qs) == 1 else TWO)[op]
        perm = qs + [i for i in range(n) if i not in qs]
        state = (matrix @ state.reshape([2] * n).transpose(perm).reshape(len(matrix), -1))
        state = state.reshape([2] * n).transpose(np.argsort(perm)).ravel()
    return state


def test_fresh_mixed_phase_and_reversed_nonlocal_cx():
    rng = random.Random(310126)
    for _ in range(24):
        n = rng.randrange(2, 7)
        gates = [(rng.choice(tuple(TWO)), *rng.sample(range(n), 2))
                 if rng.random() < .35 else (rng.choice(tuple(ONE)), rng.randrange(n))
                 for _ in range(36)]
        program = compile_gates(n, gates)
        ref = dense(n, gates)
        mps = execute(program, 'mps', max_bond=64)
        assert abs(np.vdot(ref, mps.statevector())) > 1 - 1e-12
        exact = execute(program)
        tensor = ref.reshape([2] * n)
        for i in range(n):
            x = np.vdot(tensor, np.flip(tensor, axis=i))
            diag = np.moveaxis(tensor, i, -1) * np.array([1, -1])
            z = np.vdot(tensor, np.moveaxis(diag, -1, i))
            assert abs(complex(exact.pauli_expectation(1 << i, 0)) - x) < 1e-12
            assert abs(complex(exact.pauli_expectation(0, 1 << i)) - z) < 1e-12
    with pytest.raises(ValueError):
        compile_gates(257, [])
    with pytest.raises(ValueError):
        execute(compile_gates(65, []), 'mps')


def signed_rational(locations, n):
    dist = {0: F(1)}
    for location in locations:
        nxt = {}
        for mask, p in dist.items():
            for signature, q in [(0, 1 - sum(q for _, q in location)), *location]:
                nxt[mask ^ signature] = nxt.get(mask ^ signature, F(0)) + p * q
        dist = nxt
    return np.array([float(dist.get(i, F(0)) - dist.get(i | (1 << n), F(0)))
                     for i in range(1 << n)])


def test_fresh_incremental_updates_match_full_rational_convolution():
    rng = random.Random(81026)
    for _ in range(24):
        n = rng.randrange(1, 7)
        def randloc():
            return [(rng.randrange(1 << (n + 1)), F(rng.randrange(1, 8), 100))
                    for _ in range(3)]
        locations = [randloc() for _ in range(6)]
        state = IncrementalWalsh(n, locations)
        for _ in range(8):
            i = rng.randrange(len(locations))
            candidate = randloc()
            state.patch([(locations[i], candidate, 1)])
            locations[i] = candidate
            np.testing.assert_allclose(state.transform(1), signed_rational(locations, n),
                                       atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        IncrementalWalsh(25, [])
