"""Bounded rational dot products with exact modular certificates.

This is exact-domain arithmetic, not an arithmetic tensor geometry theorem.
The Fermat numbers used here are pairwise coprime; their primality is irrelevant.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

MAX_TERMS = 256
MAX_BITS = 256
MODULI = tuple((1 << (1 << k)) + 1 for k in range(10))


@dataclass(frozen=True)
class RationalDotCertificate:
    """Canonical minimal CRT prefix and reduced rational output."""

    scales: tuple[int, int]
    bound: int
    residues: tuple[int, ...]
    value: Fraction


def _vector(values):
    if type(values) not in (tuple, list) or not 1 <= len(values) <= MAX_TERMS:
        raise ValueError('invalid rational dot length')
    out = []
    scale = 1
    for value in values:
        if type(value) not in (int, Fraction):
            raise ValueError('expected int or Fraction')
        q = Fraction(value)
        if max(q.numerator.bit_length(), q.denominator.bit_length()) > MAX_BITS:
            raise ValueError('rational coefficient exceeds bit budget')
        scale = lcm(scale, q.denominator)
        if scale.bit_length() > MAX_BITS:
            raise ValueError('common denominator exceeds bit budget')
        out.append(q)
    return tuple(out), scale


def _inputs(left, right):
    a, na = _vector(left)
    b, nb = _vector(right)
    if len(a) != len(b):
        raise ValueError('mismatched rational dot lengths')
    return a, b, na, nb


def _scaled(values, scale):
    return tuple(q.numerator * (scale // q.denominator) for q in values)


def _bound(a, b):
    # Both inequalities are valid; take their tighter bound without
    # constructing each potentially large exact product.
    return min(max(map(abs, a)) * sum(map(abs, b)),
               max(map(abs, b)) * sum(map(abs, a)))


def _prefix(bound):
    product = 1
    for k in range(len(MODULI) + 1):
        if product > 2 * bound:
            return MODULI[:k]
        if k < len(MODULI):
            product *= MODULI[k]
    raise ValueError('rational dot exceeds CRT capacity')


def certify_rational_dot(left, right):
    """Compute a bounded exact rational dot without a direct wide dot product."""
    a, b, na, nb = _inputs(left, right)
    x, y = _scaled(a, na), _scaled(b, nb)
    bound = _bound(x, y)
    residues = []
    n, product = 0, 1
    for modulus in _prefix(bound):
        residue = sum((u % modulus) * (v % modulus)
                      for u, v in zip(x, y, strict=True)) % modulus
        residues.append(residue)
        n += product * ((residue - n) * pow(product, -1, modulus) % modulus)
        product *= modulus
    if n > product // 2:
        n -= product
    return RationalDotCertificate((na, nb), bound, tuple(residues), Fraction(n, na * nb))


def verify_rational_dot(left, right, certificate):
    """Verify residues and the uniqueness interval without reconstructing CRT.

    Invalid input or an unsupported arithmetic budget raises ValueError.
    A false or malformed certificate returns False.
    """
    a, b, na, nb = _inputs(left, right)
    x, y = _scaled(a, na), _scaled(b, nb)
    bound = _bound(x, y)
    moduli = _prefix(bound)
    if (type(certificate) is not RationalDotCertificate
            or type(certificate.scales) is not tuple
            or len(certificate.scales) != 2
            or any(type(s) is not int for s in certificate.scales)
            or certificate.scales != (na, nb)
            or type(certificate.bound) is not int or certificate.bound != bound
            or type(certificate.residues) is not tuple
            or len(certificate.residues) != len(moduli)
            or type(certificate.value) is not Fraction):
        return False

    q = certificate.value
    # The denominator must divide the normalization denominator. Bound the
    # numerator before performing any multiplication on certificate data.
    den = na * nb
    if (q.denominator > den or den % q.denominator
            or q.numerator.bit_length() > bound.bit_length() or abs(q.numerator) > bound):
        return False
    n = q.numerator * (den // q.denominator)
    if abs(n) > bound:
        return False
    for modulus, claimed in zip(moduli, certificate.residues, strict=True):
        if type(claimed) is not int or not 0 <= claimed < modulus or n % modulus != claimed:
            return False
        # Independently fold the input dot in Z/modulus without calling
        # the reconstruction path or relying on its residue accumulator.
        check = 0
        for u, v in zip(x, y, strict=True):
            check = (check + (u % modulus) * (v % modulus)) % modulus
        if check != claimed:
            return False
    return True
