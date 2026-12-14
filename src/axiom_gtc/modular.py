"""Bounded finite-field rank and small integer Smith invariant factors.

The latter is an intentionally exponential reference oracle, not an SNF
production algorithm and not a producer of unimodular transforms.
"""
from itertools import combinations
from fractions import Fraction
from math import gcd, comb
from .bounds import budget, exact
from .core import _shape, _prime, _integer


def finite_field_rank(matrix, p, *, max_operations=1_000_000):
    _prime(p)
    m,n = _shape(matrix)
    if any(type(x) is not int for row in matrix for x in row):
        raise TypeError('integer entries required')
    if min(m,n)*m*n*2 > budget(max_operations):
        raise ValueError('rank work budget exceeded')
    a = [[x%p for x in row] for row in matrix]
    r = 0
    for j in range(n):
        k = next((i for i in range(r,m) if a[i][j]),None)
        if k is None:
            continue
        a[r],a[k] = a[k],a[r]
        inv = pow(a[r][j],-1,p)
        a[r] = [x*inv%p for x in a[r]]
        for i in range(r+1,m):
            c = a[i][j]
            if c:
                a[i] = [(x-c*y)%p for x,y in zip(a[i],a[r])]
        r += 1
        if r == m:
            break
    return r


def _det(a):
    # Bareiss elimination, exact division and row pivoting.
    a = [list(row) for row in a]
    n,prev,sign = len(a),1,1
    for j in range(n-1):
        k = next((i for i in range(j,n) if a[i][j]),None)
        if k is None:
            return 0
        if k != j:
            a[j],a[k] = a[k],a[j]
            sign = -sign
        pivot = a[j][j]
        for i in range(j+1,n):
            for k in range(j+1,n):
                q,r = divmod(a[i][k]*pivot-a[i][j]*a[j][k],prev)
                if r:
                    raise ArithmeticError('nonexact Bareiss division')
                a[i][k] = exact(q)
            a[i][j] = 0
        prev = pivot
    return sign*a[-1][-1]


def smith_invariants(matrix, *, max_minor_work=100_000):
    """Nonnegative diagonal invariant factors, including rank-deficiency zeros.

    Determinantal divisors via bounded minor enumeration; no U,V matrices.
    """
    m,n = _shape(matrix)
    if any(type(x) is not int for row in matrix for x in row):
        raise TypeError('integer entries required')
    if max(m,n)>8 or sum(comb(m,k)*comb(n,k)*k**3 for k in range(1,min(m,n)+1)) > budget(max_minor_work):
        raise ValueError('minor work budget exceeded')
    last, out = 1, []
    for k in range(1,min(m,n)+1):
        g = 0
        for rr in combinations(range(m),k):
            for cc in combinations(range(n),k):
                g = gcd(g,_det([[matrix[i][j] for j in cc] for i in rr]))
                if g == last:
                    break
            if g == last:
                break
        if not g:
            out.extend([0]*(min(m,n)-len(out)))
            break
        if g%last:
            raise ArithmeticError('invalid determinantal divisor')
        out.append(g//last)
        last = g
    return tuple(out)


def rational_reconstruct(residue, modulus, numerator_bound, denominator_bound):
    """Unique reduced a/b with |a|<=A, 1<=b<=B, gcd(b,m)=1 and a=x*b mod m.

    Requires m>1, A>=0, 1<=B<m and 2*A*B<m. Bounds are supplied by
    the caller, not inferred. No solution or uncertified uniqueness rejects.
    Extended Euclid on (m,x mod m) finds the first small remainder; verify
    all certificate conditions before accepting.
    """
    x,m,A,B = map(_integer,(residue,modulus,numerator_bound,denominator_bound))
    if not (m>1 and A>=0 and 1<=B<m and 2*A*B<m):
        raise ValueError('invalid rational reconstruction bounds')
    x %= m
    r0,r1,t0,t1 = m,x,0,1
    while r1>A:
        q,r = divmod(r0,r1)
        r0,r1,t0,t1 = r1,r,t1,t0-q*t1
    a,b = (r1,t1) if t1>0 else (-r1,-t1)
    if not (1<=b<=B and abs(a)<=A and gcd(a,b)==1 and gcd(b,m)==1 and (a-x*b)%m==0):
        raise ValueError('no certified rational reconstruction')
    return exact(Fraction(a,b))
