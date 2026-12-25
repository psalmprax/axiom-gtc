"""Exact F_5^d zero-dot-product incidence matvec via finite-field Fourier sums.

Special structured family only: A[u,v] = 1{dot(u,v) == 0 mod 5}.
The output is exact for integer vectors whose absolute-sum bound fits the
signed CRT interval. No general dense matrix multiplication claim.
"""
from __future__ import annotations

import numpy as np

PRIMES = (65521, 65551)
MAX_DIMENSION = 6


def _vector(values, dimension):
    if type(dimension) is not int or not 1 <= dimension <= MAX_DIMENSION:
        raise ValueError("dimension outside bounded study")
    x = np.asarray(values)
    if x.shape != (5**dimension,) or x.dtype.kind not in "iu":
        raise ValueError("expected one integer per base-5 coordinate")
    return x


def _residue(values, dimension, modulus):
    # Both admitted moduli are prime and contain a primitive fifth root.
    if modulus not in PRIMES:
        raise ValueError("unsupported transform modulus")
    root = next(r for r in (pow(g, (modulus - 1) // 5, modulus) for g in range(2, 20))
                if r != 1)
    assert pow(root, 5, modulus) == 1
    matrix = np.array([[pow(root, i*j, modulus) for j in range(5)] for i in range(5)],
                      dtype=np.int64)
    f = np.remainder(values, modulus).astype(np.int64).reshape((5,) * dimension)
    for axis in range(dimension):
        moved = np.moveaxis(f, axis, 0)
        out = (matrix @ moved.reshape(5, -1)) % modulus
        f = np.moveaxis(out.reshape(moved.shape), 0, axis)
    flat = f.reshape(-1)
    ids = np.arange(len(flat), dtype=np.int64)
    result = np.full(len(flat), flat[0], dtype=np.int64)
    # Character orthogonality: 1[dot=0] = 5^-1 sum_t root^(t dot).
    for t in range(1, 5):
        work = ids.copy()
        address = np.zeros_like(ids)
        stride = 1
        for _ in range(dimension):
            address += ((work % 5) * t % 5) * stride
            work //= 5
            stride *= 5
        result += flat[address]
    return (result * pow(5, -1, modulus)) % modulus


def incidence_exact(values, dimension):
    """Signed exact matvec, falling back from one modulus to two as needed."""
    x = _vector(values, dimension)
    p, q = PRIMES
    bound = sum(abs(int(v)) for v in x)
    if bound > (p*q-1)//2:
        raise ValueError("signed CRT capacity exceeded")
    a = _residue(x, dimension, p)
    modulus = p
    if bound > (p-1)//2:
        b = _residue(x, dimension, q)
        a += p * (((b-a) * pow(p, -1, q)) % q)
        modulus *= q
    a = np.where(a > modulus//2, a-modulus, a)
    if np.any(np.abs(a) > bound):
        raise ArithmeticError("CRT reconstruction exceeds certified sum bound")
    return a
