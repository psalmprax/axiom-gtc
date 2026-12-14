"""Small reference implementations, using exact integer/rational arithmetic.

The planar cost is a shared-index geometric model, not a physical cost model.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isqrt, isfinite
from .bounds import MAX_BITS, MAX_ENTRIES, MAX_DIM, MAX_WORK, bounded_items, exact, budget, dot

MAX_CHAIN = 128
MAX_PRIME = 2**31 - 1


def _integer(x):
    if type(x) is not int:
        raise TypeError("expected an integer")
    return exact(x)


def _shape(a):
    if not isinstance(a, (list, tuple)) or not a or not isinstance(a[0], (list, tuple)) or not a[0]:
        raise ValueError("matrix must be nonempty and rectangular")
    n = len(a[0])
    if len(a)*n > MAX_ENTRIES:
        raise ValueError("matrix entry budget exceeded")
    for row in a:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError("matrix must be rectangular")
        for x in row:
            exact(x)
    return len(a), n


def matmul(a, b, *, max_multiplications=1_000_000):
    m, k = _shape(a)
    k2, n = _shape(b)
    if k != k2:
        raise ValueError("incompatible shapes")
    if m*n > MAX_ENTRIES or m*k*n > budget(max_multiplications):
        raise ValueError("matrix result or work budget exceeded")
    cols = list(zip(*b))
    return [[dot(zip(row, col)) for col in cols] for row in a]


@dataclass(frozen=True)
class ChainPlan:
    dimensions: tuple
    multiplications: int
    tree: object


def chain_plan(dimensions, *, max_intermediate_entries=None):
    """Optimal classical matrix-chain scalar multiplication count (O(n^3))."""
    d = tuple(bounded_items(dimensions, MAX_CHAIN + 1))
    if not 2 <= len(d) <= MAX_CHAIN + 1 or any(not 0 < _integer(x) <= MAX_DIM for x in d):
        raise ValueError("require 1..128 matrices with positive dimensions")
    n = len(d)-1
    if max_intermediate_entries is not None:
        budget(max_intermediate_entries, MAX_ENTRIES)
        if any(a*b > max_intermediate_entries for a,b in zip(d,d[1:])):
            raise ValueError("input entry budget exceeded")
    cost = [[0]*n for _ in range(n)]
    tree = [[i if i == j else None for j in range(n)] for i in range(n)]
    for length in range(2, n+1):
        for i in range(n-length+1):
            j = i+length-1
            candidates = []
            if max_intermediate_entries is None or d[i]*d[j+1] <= max_intermediate_entries:
                candidates = [(cost[i][k]+cost[k+1][j]+d[i]*d[k+1]*d[j+1], k) for k in range(i,j) if tree[i][k] is not None and tree[k+1][j] is not None]
            if candidates:
                best, k = min(candidates)
                cost[i][j] = best
                tree[i][j] = (tree[i][k], tree[k+1][j])
    if tree[0][-1] is None:
        raise ValueError("no feasible chain under entry budget")
    return ChainPlan(d, cost[0][-1], tree[0][-1])


def execute_chain(matrices, *, max_multiplications=1_000_000):
    """Plan internally, reject work above a scalar multiplication budget."""
    budget(max_multiplications)
    if not 1 <= len(matrices) <= MAX_CHAIN:
        raise ValueError("invalid matrix count")
    shapes = [_shape(a) for a in matrices]
    if any(a[1] != b[0] for a,b in zip(shapes, shapes[1:])):
        raise ValueError("incompatible chain")
    if sum(m*n for m,n in shapes) > MAX_ENTRIES:
        raise ValueError("aggregate input entry budget exceeded")
    plan = chain_plan([shapes[0][0]]+[s[1] for s in shapes], max_intermediate_entries=MAX_ENTRIES)
    if plan.multiplications > max_multiplications:
        raise ValueError("multiplication budget exceeded")
    def run(node):
        if type(node) is int:
            return [list(row) for row in matrices[node]]
        return matmul(run(node[0]), run(node[1]), max_multiplications=max_multiplications)
    return run(plan.tree), plan


def _prime(p):
    _integer(p)
    if not 2 <= p <= MAX_PRIME or (p != 2 and (p % 2 == 0 or any(p % i == 0 for i in range(3, isqrt(p)+1, 2)))):
        raise ValueError("require prime in [2, 2**31-1]")


def valuation(x, p):
    """v_p(x) for nonzero rational x; zero deliberately excluded."""
    _prime(p)
    if type(x) not in (int, Fraction):
        raise TypeError("exact integer or Fraction required")
    q = Fraction(exact(x))
    if not q:
        raise ValueError("valuation of zero is infinite")
    def v(n):
        n, k = abs(n), 0
        while n % p == 0:
            n //= p
            k += 1
        return k
    return v(q.numerator)-v(q.denominator)


def padic_abs(x,p):
    _prime(p)
    if type(x) not in (int, Fraction):
        raise TypeError("exact integer or Fraction required")
    exact(x)
    if not x:
        return Fraction(0)
    v = valuation(x,p)
    # The prime power divides the bounded numerator or denominator.
    return exact(Fraction(p)**(-v))


def crt(residues, moduli):
    """Return canonical nonnegative solution and product of coprime moduli."""
    residues = bounded_items(residues, 128)
    moduli = bounded_items(moduli, 128)
    if len(residues) != len(moduli) or not moduli:
        raise ValueError("require equal nonempty sequences")
    x, m = 0, 1
    for a,p in zip(residues, moduli):
        _integer(a); _integer(p)
        if p <= 1 or gcd(m,p) != 1:
            raise ValueError("moduli must be pairwise coprime and >1")
        x += m*((a-x)*pow(m,-1,p) % p)
        m = exact(m*p)
    return x,m


def _hull(points):
    def point(p):
        x,y = p
        for v in (x,y):
            if type(v) not in (int,float,Fraction) or (type(v) is float and not isfinite(v)):
                raise ValueError("require finite real coordinates")
        return exact(Fraction(x)), exact(Fraction(y))
    pts = sorted(set(map(point,bounded_items(points, 4096))))
    if not pts:
        raise ValueError("require at least one site")
    if len(pts) == 1:
        return pts
    def cross(o,a,b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def half(seq):
        h=[]
        for p in seq:
            while len(h)>=2 and cross(h[-2],h[-1],p)<=0:
                h.pop()
            h.append(p)
        return h
    return half(pts)[:-1]+half(reversed(pts))[:-1]


def _log_interval(x, terms):
    # 2*atanh(t), t=(x-1)/(x+1), with a geometric tail bound.
    t = (x-1)/(x+1)
    power, total = t, Fraction(0)
    for k in range(terms):
        total += power/(2*k+1)
        power *= t*t
    return 2*total, 2*(total + power/((2*terms+1)*(1-t*t)))


def planar_cost_interval(points, d=2, *, precision=40):
    """Certified rational enclosure of planar shared-index cost.

    Distance interval grid is 2**-precision. Logarithms use rational
    series with explicit remainder; precision is not a relative error promise.
    """
    if not 1 <= _integer(d) < 2**64 or not 1 <= _integer(precision) <= 128:
        raise ValueError("invalid dimension or precision")
    h = _hull(points)
    if len(h) == 1 or d == 1:
        return Fraction(0), Fraction(0)
    scale = 1 << precision
    lo = hi = 0
    for a,b in zip(h,h[1:]+h[:1]):
        sq = (a[0]-b[0])**2 + (a[1]-b[1])**2
        scaled = sq*scale**2
        r = isqrt(scaled.numerator//scaled.denominator)
        lo += r
        hi += r if r*r == scaled else r+1
    e = d.bit_length()-1
    if d == 1 << e:
        loglo = loghi = Fraction(e)
    else:
        # t <= 1/3; using precision+4 terms is conservative.
        al,ah = _log_interval(Fraction(d,1<<e), precision+4)
        bl,bh = _log_interval(Fraction(2), precision+4)
        loglo,loghi = e+al/bh,e+ah/bl
    return Fraction(lo,2*scale)*loglo, Fraction(hi,2*scale)*loghi


def planar_shared_bit_cost(points, d=2):
    """Float compatibility wrapper; use planar_cost_interval for guarantees."""
    lo,hi = planar_cost_interval(points,d)
    if hi and (not lo or hi-lo > lo/Fraction(10**9)):
        # Do not consume a caller-supplied iterator twice. The interval API
        # allows increased precision explicitly.
        raise ArithmeticError("float cost not certified to relative tolerance; use interval API")
    result = float((lo+hi)/2)
    if not isfinite(result) or (result == 0 and lo > 0):
        raise OverflowError("geometric cost not representable")
    return result


def crt_recover(residues, moduli, lower, upper):
    """Recover unique integer within independently provided inclusive bounds."""
    _integer(lower); _integer(upper)
    if lower > upper:
        raise ValueError("invalid reconstruction range")
    x,m = crt(residues,moduli)
    first = lower + (x-lower)%m
    if first > upper or first+m <= upper:
        raise ValueError("range has zero or multiple solutions")
    return first
