"""Deterministic logical resource bounds, not an OS sandbox."""
from fractions import Fraction
from itertools import islice

MAX_BITS = 4096
MAX_ENTRIES = 100_000
MAX_WORK = 10_000_000
MAX_DIM = 100_000


def bounded_items(items, limit):
    result = list(islice(iter(items), limit + 1))
    if len(result) > limit:
        raise ValueError('item budget exceeded')
    return result


def exact(x):
    if type(x) not in (int, Fraction):
        raise TypeError('exact integer or Fraction required')
    if x.numerator.bit_length() > MAX_BITS or x.denominator.bit_length() > MAX_BITS:
        raise ValueError('coefficient bit budget exceeded')
    return x


def budget(value, maximum=MAX_WORK):
    if type(value) is not int:
        raise TypeError('budget must be integer')
    if not 0 <= value <= maximum:
        raise ValueError('invalid budget')
    return value


def dot(pairs):
    total = 0
    for a, b in pairs:
        total = exact(total + exact(a*b))
    return total
