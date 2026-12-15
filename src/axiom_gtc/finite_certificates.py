"""Bounded dense exact research certificates; no asymptotic or native claims."""
from fractions import Fraction
from itertools import combinations, product
from math import prod

MAX_ENTRIES = 256
MAX_BITS = 256
MAX_WORK = 65536


def _shape(shape):
    if type(shape) is not tuple or not 1 <= len(shape) <= 6 or any(type(n) is not int or not 1 <= n <= 16 for n in shape) or prod(shape) > MAX_ENTRIES:
        raise ValueError('unsupported shape')
    return shape


def _field(p):
    if p is not None and (type(p) is not int or not 2 <= p <= 65521 or any(p % d == 0 for d in range(2, int(p**0.5)+1))):
        raise ValueError('expected Q or bounded prime field')


def _q(x):
    if type(x) not in (int, Fraction):
        raise ValueError('expected exact rational')
    x = Fraction(x)
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS:
        raise ValueError('coefficient bound exceeded')
    return x


def _values(values, n, p):
    if type(values) not in (list, tuple) or len(values) != n:
        raise ValueError('wrong coefficient count')
    if p is None:
        return tuple(_q(x) for x in values)
    if any(type(x) is not int or not 0 <= x < p for x in values):
        raise ValueError('expected canonical field residues')
    return tuple(values)


def _reduce(x, p):
    return _q(x) if p is None else x % p


def _indices(shape):
    return product(*(range(n) for n in shape))


def _offset(index, shape):
    k = 0
    for i, n in zip(index, shape):
        k = k*n+i
    return k


def verify_restriction(source_shape, source, target_shape, target, maps, *, prime=None):
    """Verify target = (tensor product of local maps) source, row-major."""
    s, t = _shape(source_shape), _shape(target_shape)
    _field(prime)
    if len(s) != len(t) or type(maps) not in (tuple, list) or len(maps) != len(s):
        raise ValueError('one local map per leg required')
    if prod(s)*prod(t)*(len(s)+1) > MAX_WORK:
        raise ValueError('work bound exceeded')
    a, b = _values(source, prod(s), prime), _values(target, prod(t), prime)
    m = tuple(_values(v, x*y, prime) for v,x,y in zip(maps,s,t))
    for oi, expected in zip(_indices(t), b):
        total = 0
        for ii, value in zip(_indices(s), a):
            for k, (i,j) in enumerate(zip(ii,oi)):
                value = _reduce(value*m[k][j*s[k]+i], prime)
            total = _reduce(total+value, prime)
        if total != expected:
            return False
    return True


def flattening_rank(shape, values, cut, *, prime=None):
    """Exact Gaussian rank across one nontrivial bipartition over Q or F_p."""
    shape = _shape(shape)
    _field(prime)
    if type(cut) is not tuple or not cut or len(cut) >= len(shape) or any(type(i) is not int or not 0 <= i < len(shape) for i in cut) or len(set(cut)) != len(cut):
        raise ValueError('invalid bipartition')
    right = tuple(i for i in range(len(shape)) if i not in cut)
    rs, cs = tuple(shape[i] for i in cut), tuple(shape[i] for i in right)
    n, m = prod(rs), prod(cs)
    if n*m*min(n,m) > MAX_WORK:
        raise ValueError('work bound exceeded')
    a = _values(values, prod(shape), prime)
    mat = [[0]*m for _ in range(n)]
    for ix,v in zip(_indices(shape),a):
        mat[_offset(tuple(ix[i] for i in cut),rs)][_offset(tuple(ix[i] for i in right),cs)] = v
    r = 0
    for j in range(m):
        pivot = next((i for i in range(r,n) if mat[i][j]), None)
        if pivot is None:
            continue
        mat[r],mat[pivot] = mat[pivot],mat[r]
        for i in range(r+1,n):
            if not mat[i][j]:
                continue
            f = _reduce(mat[i][j]/mat[r][j], None) if prime is None else mat[i][j]*pow(mat[r][j],-1,prime)%prime
            for k in range(j,m):
                mat[i][k] = _reduce(mat[i][k]-_reduce(f*mat[r][k],prime),prime)
        r += 1
        if r == n:
            break
    return r


def verify_two_error(shape, y, z, g, e, *, b, q, epsilon):
    """Finite ATG witness hypotheses only; not a theorem/rank-bound verifier."""
    n = prod(_shape(shape))
    if type(b) is not int or type(q) is not int or not 0 <= b <= 255 or not 1 <= q <= 255:
        raise ValueError('invalid dyadic exponents')
    eps = _q(epsilon)
    if not 0 <= eps < 1:
        raise ValueError('invalid relative error')
    y,z,g,e = (_values(v,n,None) for v in (y,z,g,e))
    if any((1<<b)%v.denominator for v in z) or any(v.denominator != 1 or v.numerator%(1<<q) for v in g):
        return False
    if any(a != _q(_q(c+d)+f) for a,c,d,f in zip(y,z,g,e)):
        return False
    # Bound accumulation as well as input coefficient sizes.
    def squared_norm(v):
        total = Fraction(0)
        for x in v:
            total = _q(total + _q(x*x))
        return total
    return squared_norm(e) <= _q(_q(eps*eps)*squared_norm(y))


def verify_decomposition(shape, values, terms, *, prime=None):
    """Check a sum of rank-one outer products in the same bounded field.

    Each term contains one vector per leg. Empty sum denotes zero.
    A verified term count is an upper bound on rank, not necessarily optimal.
    """
    shape = _shape(shape)
    _field(prime)
    if type(terms) not in (tuple, list):
        raise ValueError('expected sequence of rank-one terms')
    if len(terms) > MAX_ENTRIES or prod(shape)*max(1,len(terms))*(len(shape)+1) > MAX_WORK:
        raise ValueError('work bound exceeded')
    target = _values(values, prod(shape), prime)
    checked = []
    for term in terms:
        if type(term) not in (tuple,list) or len(term) != len(shape):
            raise ValueError('one vector per leg required')
        checked.append(tuple(_values(v,n,prime) for v,n in zip(term,shape)))
    for ix, expected in zip(_indices(shape), target):
        total = 0
        for term in checked:
            v = 1
            for i,vector in zip(ix,term):
                v = _reduce(v*vector[i],prime)
            total = _reduce(total+v,prime)
        if total != expected:
            return False
    return True


def all_cut_ranks(shape, values, *, prime=None):
    """Canonical cuts containing leg zero, excluding the full set.

    Preflight aggregate elimination work, not only individual cuts.
    """
    shape = _shape(shape)
    _field(prime)
    if len(shape) < 2:
        raise ValueError('at least two legs required')
    cuts = [(0,)+tail for k in range(len(shape)-1)
            for tail in combinations(range(1,len(shape)),k)]
    entries = prod(shape)
    def cost(cut):
        rows = prod(shape[i] for i in cut)
        return entries*min(rows,entries//rows)
    if sum(cost(cut) for cut in cuts) > MAX_WORK:
        raise ValueError('aggregate cut work bound exceeded')
    values = _values(values,entries,prime)
    return {cut:flattening_rank(shape,values,cut,prime=prime) for cut in cuts}


def rank_bounds(shape, values, *, prime=None):
    """Finite tensor-rank and subrank bounds, not asymptotic invariants.

    Slice expansion along all but a largest leg gives the universal upper
    bound; the nonzero coordinate basis expansion is a second upper bound.
    A nonzero entry certifies subrank >= 1 by local coordinate projections.
    """
    shape = _shape(shape)
    _field(prime)
    values = _values(values,prod(shape),prime)
    ranks = all_cut_ranks(shape,values,prime=prime)
    nonzeros = sum(v != 0 for v in values)
    return {'rank':(max(ranks.values()),min(nonzeros,prod(shape)//max(shape))),
            'subrank':(int(nonzeros > 0),min(ranks.values()))}
