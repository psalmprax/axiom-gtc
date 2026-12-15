"""Finite comparison of shared-index layouts under a certified geometry cost."""
from dataclasses import dataclass
from fractions import Fraction

from .euclidean_width import _coordinate, _limit, shared_index_price_bounds


MAX_LAYOUTS = 16
MAX_SITES = 64
MAX_SHARED_INDICES = 64
MAX_GEOMETRY_PROXY = 131_072


@dataclass(frozen=True)
class LayoutPrice:
    lower: Fraction
    upper: Fraction


@dataclass(frozen=True)
class LayoutComparison:
    prices: tuple[LayoutPrice, ...]
    separated_winner: int | None


def compare_shared_index_layouts(layouts, indices, *, bits=40):
    """Price the same explicit shared indices in each caller-supplied placement.

    An index is (capacity, participating_sites), where participating_sites is
    an increasing tuple of two or more distinct zero-based site IDs. Repeat
    rows are allowed: they are different edges of the same network. For every
    candidate, row i supplies the coordinates of the same site i. Geometric
    intervals may overlap; never manufacture a winner by rounding.
    """
    if type(bits) is not int or not 8 <= bits <= 80:
        raise ValueError("bits must be in [8,80]")
    layouts = tuple(tuple(tuple(map(_coordinate, _limit(p, 16)))
                          for p in _limit(layout, MAX_SITES))
                    for layout in _limit(layouts, MAX_LAYOUTS))
    if not layouts or not layouts[0] or not layouts[0][0]:
        raise ValueError("require nonempty layouts")
    n, dim = len(layouts[0]), len(layouts[0][0])
    if any(len(layout) != n or any(len(p) != dim for p in layout) for layout in layouts):
        raise ValueError("placements must describe the same site IDs and dimensions")
    parsed = []
    proxy = 0
    for edge in _limit(indices, MAX_SHARED_INDICES):
        if type(edge) not in (tuple, list) or len(edge) != 2:
            raise ValueError("invalid shared index")
        capacity, participants = edge
        ids = _limit(participants, n)
        if (type(capacity) is not int or not 1 <= capacity < 1 << 64
                or len(ids) < 2 or any(type(i) is not int or not 0 <= i < n for i in ids)
                or any(j <= i for i, j in zip(ids, ids[1:]))):
            raise ValueError("invalid shared-index capacity or participants")
        # A conservative structural proxy, not a byte, bit-work or latency bound.
        proxy += len(ids)**2 * dim * len(layouts)
        if proxy > MAX_GEOMETRY_PROXY:
            raise ValueError("layout geometry work proxy exceeded")
        parsed.append((capacity, ids))
    prices = []
    for layout in layouts:
        low = high = Fraction(0)
        for capacity, ids in parsed:
            lo, hi = shared_index_price_bounds((layout[i] for i in ids), capacity, bits=bits)
            low += lo
            high += hi
        prices.append(LayoutPrice(low, high))
    best = min(range(len(prices)), key=lambda i: (prices[i].upper, i))
    winner = best if all(best == i or prices[best].upper < p.lower
                        for i, p in enumerate(prices)) else None
    return LayoutComparison(tuple(prices), winner)
