"""Certified segment-normalized mean width of bounded rational site sets."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import isqrt


MAX_SITES = 256
MAX_DIMENSION = 16
MAX_COORDINATE_BITS = 128


@dataclass(frozen=True)
class NormalizedWidth:
    lower: Fraction
    upper: Fraction
    affine_rank_at_least: int
    # In affine rank <= 2 the width equals exact_scale * sum(sqrt(q) for q in squared).
    exact_scale: Fraction | None
    squared: tuple[Fraction, ...] | None


def _limit(values, cap):
    try:
        out = tuple(islice(iter(values), cap + 1))
    except TypeError as exc:
        raise ValueError("expected an iterable of sites or coordinates") from exc
    if len(out) > cap:
        raise ValueError("site or dimension limit exceeded")
    return out


def _coordinate(x):
    if type(x) not in (int, Fraction):
        raise ValueError("require exact rational coordinates")
    x = Fraction(x)
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_COORDINATE_BITS:
        raise ValueError("coordinate bit limit exceeded")
    return x


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Fraction(0))


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def _dist(a, b):
    v = _sub(a, b)
    return _dot(v, v)


def _sqrt_bounds(q, bits):
    scale = 1 << bits
    n = isqrt((q.numerator << (2*bits)) // q.denominator)
    low = Fraction(n, scale)
    return low, low if low*low == q else Fraction(n+1, scale)


def _sum_bounds(qs, bits):
    lo = hi = Fraction(0)
    for q in qs:
        a, b = _sqrt_bounds(q, bits)
        lo += a
        hi += b
    return lo, hi


def _orientation(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _chain(projected):
    out = []
    for p in projected:
        while len(out) > 1 and _orientation(out[-2], out[-1], p) <= 0:
            out.pop()
        out.append(p)
    return out[:-1]


def _planar_radicals(sites, coordinates):
    lookup = dict(zip(coordinates, sites, strict=True))
    keys = sorted(lookup)
    hull = _chain(keys) + _chain(reversed(keys))
    return tuple(_dist(lookup[x], lookup[y])
                 for x, y in zip(hull, hull[1:] + hull[:1], strict=True))


def _tree_bounds(points, bits):
    best = {i: _dist(points[0], points[i]) for i in range(1, len(points))}
    diameter = max(best.values())
    tree = []
    while best:
        i = min(best, key=lambda j: (best[j], j))
        tree.append(best.pop(i))
        for j, old in best.items():
            q = _dist(points[i], points[j])
            diameter = max(diameter, q)
            if q < old:
                best[j] = q
    lo, _ = _sqrt_bounds(diameter, bits)
    _, tree_hi = _sum_bounds(tree, bits)
    box = sum((max(col) - min(col) for col in zip(*points, strict=True)), Fraction(0))
    return lo, min(tree_hi, box)


def normalized_mean_width(sites, *, bits=40):
    """Enclose E[directional width] / E[abs(U[0])] with rational endpoints.

    U is uniform on the ambient unit sphere. In affine ranks 0–2 the
    radical expression is exact; bits controls outward rounding of those
    lengths. In higher rank the analytic enclosure need not close as bits
    increases. This evaluates a finite-site price, not a tensor spectrum.
    """
    if type(bits) is not int or not 8 <= bits <= 80:
        raise ValueError("bits must be in [8,80]")
    points = [tuple(map(_coordinate, _limit(row, MAX_DIMENSION)))
              for row in _limit(sites, MAX_SITES)]
    if not points or not points[0] or any(len(p) != len(points[0]) for p in points):
        raise ValueError("require common nonzero dimension")
    points = sorted(set(points))
    one = Fraction(1)
    if len(points) == 1:
        return NormalizedWidth(Fraction(0), Fraction(0), 0, one, ())

    shifted = [_sub(p, points[0]) for p in points]
    norms = [_dot(v, v) for v in shifted]
    ai = max(range(len(points)), key=norms.__getitem__)
    a, aa = shifted[ai], norms[ai]
    avs = [_dot(a, v) for v in shifted]
    gram = [aa*vv - av*av for vv, av in zip(norms, avs, strict=True)]
    bi = max(range(len(points)), key=gram.__getitem__)
    det = gram[bi]
    if not det:
        squared = (aa,)  # lexicographic first point is one segment endpoint.
        return NormalizedWidth(*_sum_bounds(squared, bits), 1, one, squared)
    b, ab, bb = shifted[bi], avs[bi], norms[bi]
    bvs = [_dot(b, v) for v in shifted]
    coordinates = tuple(zip(avs, bvs, strict=True))
    if all(det*vv == bb*av*av - 2*ab*av*bv + aa*bv*bv
           for vv, (av, bv) in zip(norms, coordinates, strict=True)):
        squared = _planar_radicals(shifted, coordinates)
        lo, hi = _sum_bounds(squared, bits)
        return NormalizedWidth(lo/2, hi/2, 2, Fraction(1, 2), squared)

    # Work in the projection plane without irrational basis vectors, using
    # exact Gram inverse coefficients. The coordinates retain the 2-D hull.
    projected = []
    for av, bv in coordinates:
        s, t = (bb*av - ab*bv)/det, (aa*bv - ab*av)/det
        projected.append(tuple(s*x + t*y for x, y in zip(a, b, strict=True)))
    lo_plane, hi_plane = _sum_bounds(_planar_radicals(projected, coordinates), bits)
    residual = sorted(set(_sub(v, p) for v, p in zip(shifted, projected, strict=True)))
    _, hi_residual = _tree_bounds(residual, bits)
    lo, hi = _tree_bounds(shifted, bits)
    return NormalizedWidth(max(lo, lo_plane/2), min(hi, hi_plane/2 + hi_residual),
                           3, None, None)


def shared_index_price_bounds(sites, index_size, *, bits=40):
    """Enclose segment-normalized width times log2(index_size).

    This prices one explicitly described shared index. Applying any
    spectral or arithmetic theorem to a tensor needs separate hypotheses.
    """
    from .core import _log_interval

    if type(index_size) is not int or not 1 <= index_size < 1 << 64:
        raise ValueError("index_size must be in [1, 2**64)")
    width = normalized_mean_width(sites, bits=bits)
    exponent = index_size.bit_length()-1
    if index_size == 1 << exponent:
        return width.lower*exponent, width.upper*exponent
    # Positive intervals and exponent reduction leave the series in [1, 2).
    al, ah = _log_interval(Fraction(index_size, 1 << exponent), bits+4)
    bl, bh = _log_interval(Fraction(2), bits+4)
    return width.lower*(exponent+al/bh), width.upper*(exponent+ah/bl)
