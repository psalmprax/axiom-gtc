"""Bounded five-cycle contraction planning and conditional asymptotic rank bounds.

The geometry certificate is distinct from finite trace execution. The rank
bounds use the theorem of Anand (arXiv:2611.36285v1, Prop. 6.3); they neither
construct a separated decomposition nor bound arbitrary arithmetic circuits.
The planner exhaustively enumerates adjacent contractions on a labelled cycle;
its finite operation counts are independent of that theorem.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import prod
import numpy as np

_MAX_DIM = 4096
_INT64_MAX = (1 << 63) - 1


def _dims(q):
    if type(q) is not tuple or len(q) != 5 or any(type(x) is not int or not 1 <= x <= _MAX_DIM for x in q):
        raise ValueError('five integer bond dimensions in [1,4096] required')
    return q


@dataclass(frozen=True)
class FiveCycleRankBounds:
    """The twelfth powers are exact rational bounds on asymptotic rank."""
    lower_power12: int
    upper_power12: Fraction
    flattening_lower: int
    finite_rank_lower: int
    finite_rank_naive_upper: int


def _ceil_root(n, k):
    # Exact integer root ceiling avoids unsafe floating rounding.
    lo, hi = 0, 1 << ((n.bit_length() + k - 1) // k)
    while lo < hi:
        m = (lo + hi) // 2
        if m**k >= n: hi = m
        else: lo = m + 1
    return lo


def five_cycle_rank_bounds(q):
    """Prop. 6.3 (conditional on cited theorem); edge i joins i,i+1 mod 5.

    Flattening and naive finite upper bounds are unconditional. A finite
    separated tensor rank is integral and at least the asymptotic rank.
    """
    q = _dims(q)
    p, m = prod(q), min(q)
    lower = max(m**49, (p // m)**12)
    upper = Fraction(p**12, m**11)
    return FiveCycleRankBounds(lower, upper, p // m, _ceil_root(lower, 12), p)


@dataclass(frozen=True)
class CycleTracePlan:
    q: tuple
    # Each entry gives adjacent original-index blocks (left,right); the final
    # two-block merge is a scalar contraction rather than a square product.
    merges: tuple
    multiplications: int
    additions: int
    peak_intermediate_elements: int


def _shape(block, q):
    return q[(block[0] - 1) % 5], q[block[-1]]


def _plans(q):
    """Every adjacent-pair merge schedule, including arbitrary cyclic cuts."""
    def walk(blocks, steps, muls, adds, peak):
        # Inputs are reference-only. Live intermediates exclude original arrays.
        live = sum(prod(_shape(b, q)) for b in blocks if len(b) > 1)
        n = len(blocks)
        if n == 2:
            a,b = blocks
            r,c = _shape(a, q)
            cost = r*c
            yield CycleTracePlan(q, steps + ((a,b),), muls + cost,
                                 adds + cost - 1, max(peak, live + 1))
            return
        for i in range(n):
            j = (i+1) % n
            a,b = blocks[i],blocks[j]
            r,k = _shape(a, q); kb,c = _shape(b,q)
            if k != kb: raise AssertionError('malformed cycle adjacency')
            merged = a+b
            next_blocks = (merged,) + tuple(blocks[(j+l) % n] for l in range(1,n-1))
            yield from walk(next_blocks, steps+((a,b),), muls+r*k*c,
                            adds+r*c*(k-1), max(peak, live+r*c))
    yield from walk(tuple((i,) for i in range(5)), (), 0,0,0)


def plan_cycle_trace(q, *, max_intermediate_elements=16_777_216, max_multiplications=1_000_000_000):
    """Optimal by multiplication count, then additions, then live elements.

    Search scope is exactly 5*4*3=60 adjacent-pair schedules. Disconnected
    outer products, Strassen-style multiplication and slicing are outside it.
    Caps are logical elements and arithmetic work, not an OS memory guarantee.
    """
    q = _dims(q)
    if type(max_intermediate_elements) is not int or max_intermediate_elements < 1:
        raise ValueError('positive element cap required')
    if type(max_multiplications) is not int or max_multiplications < 1:
        raise ValueError('positive multiplication cap required')
    candidates = (p for p in _plans(q) if p.peak_intermediate_elements <= max_intermediate_elements and p.multiplications <= max_multiplications)
    return min(candidates, key=lambda p:(p.multiplications,p.additions,p.peak_intermediate_elements,p.merges), default=None)


def verify_cycle_trace_plan(plan):
    if type(plan) is not CycleTracePlan: return False
    try:
        q = _dims(plan.q)
        blocks = [(i,) for i in range(5)]
        muls = adds = peak = 0
        if len(plan.merges) != 4:return False
        for i,(l,r) in enumerate(plan.merges):
            pos = blocks.index(l)
            if blocks[(pos+1)%len(blocks)] != r:return False
            live = sum(prod(_shape(b,q)) for b in blocks if len(b)>1)
            if i==3:
                m = prod(_shape(l,q)); muls+=m; adds+=m-1
                peak=max(peak,live+1)
                break
            x,k=_shape(l,q); kb,y=_shape(r,q)
            if k!=kb:return False
            muls+=x*k*y; adds+=x*y*(k-1); peak=max(peak,live+x*y)
            blocks=[l+r]+[blocks[(pos+2+j)%len(blocks)] for j in range(len(blocks)-2)]
        return (muls,adds,peak)==(plan.multiplications,plan.additions,plan.peak_intermediate_elements)
    except (TypeError,ValueError,IndexError):return False


def execute_cycle_trace(matrices, plan):
    """Trace(A0 A1 A2 A3 A4), no conjugation. Int64 result is exact if
    conservative overflow check passes; float64/complex128 only approximate.
    """
    if not verify_cycle_trace_plan(plan): raise ValueError('invalid plan')
    if type(matrices) is not tuple or len(matrices) != 5: raise ValueError('five matrices required')
    if any(type(a) is not np.ndarray or a.shape != _shape((i,),plan.q) or a.dtype not in (np.dtype('int64'),np.dtype('float64'),np.dtype('complex128')) for i,a in enumerate(matrices)):
        raise ValueError('matrix shape or dtype')
    if len({a.dtype for a in matrices}) != 1: raise ValueError('mixed dtype')
    if matrices[0].dtype == np.dtype('int64'):
        maxima = [max(1, abs(int(a.min())),abs(int(a.max()))) for a in matrices]
        if prod(plan.q)*prod(maxima)>_INT64_MAX: raise OverflowError('conservative integer bound exceeds int64')
    elif any(not np.isfinite(a).all() for a in matrices): raise ValueError('nonfinite input')
    live = {(i,):a for i,a in enumerate(matrices)}
    for i,(l,r) in enumerate(plan.merges):
        a,b = live.pop(l),live.pop(r)
        if i==3:
            with np.errstate(over='raise',invalid='raise'):
                v = np.einsum('ij,ji->',a,b,optimize=False)
            if not np.isfinite(v): raise ArithmeticError('nonfinite contraction')
            return v
        with np.errstate(over='raise',invalid='raise'):
            c = a @ b
        if not np.isfinite(c).all(): raise ArithmeticError('nonfinite contraction')
        live[l+r] = c
        # Drop consumed intermediate arrays before the next allocation.
        del a,b,c
    raise AssertionError('not scalar')


@dataclass(frozen=True)
class FivePointPriceAudit:
    pseudometric: bool
    psd_sufficient_for_copositive: bool
    selection_inequality: bool
    sides: Fraction
    diagonals: Fraction
    longest_side_opposites: tuple
    selection_slack: tuple
    bound_slack: Fraction


def _det(a):
    a = [list(row) for row in a]; ans = Fraction(1)
    for i in range(len(a)):
        k = next((k for k in range(i,len(a)) if a[k][i]),None)
        if k is None:return Fraction(0)
        if k!=i:a[i],a[k]=a[k],a[i];ans=-ans
        piv=a[i][i];ans*=piv
        for k in range(i+1,len(a)):
            factor=a[k][i]/piv
            for j in range(i+1,len(a)):a[k][j]-=factor*a[i][j]
    return ans


def audit_five_point_price_matrix(matrix):
    """Necessary CAT(0) selection test; exact PSD only a sufficient copositive test.

    This cannot establish that a candidate metric embeds in CAT(0) or that it
    is a realizable tensor spectral point. Failure of the selection inequality
    does exclude CAT(0), assuming the cited theorem.
    """
    if type(matrix) is not tuple or len(matrix)!=5 or any(type(r) is not tuple or len(r)!=5 for r in matrix):raise ValueError('5x5 rational matrix required')
    if any(type(x) not in (int,Fraction) or max(x.numerator.bit_length(),x.denominator.bit_length())>128 for r in matrix for x in r):raise ValueError('bounded exact rationals required')
    p=tuple(tuple(Fraction(x) for x in r) for r in matrix)
    if any(p[i][j]!=p[j][i] for i in range(5) for j in range(5)):raise ValueError('symmetric matrix required')
    if any(p[i][i] for i in range(5)) or any(x<0 for r in p for x in r):raise ValueError('zero diagonal and nonnegative distances required')
    metric=all(p[i][j]<=p[i][k]+p[k][j] for i in range(5) for j in range(5) for k in range(5))
    q=tuple(tuple(1-2*x for x in r) for r in p)
    psd=True
    for mask in range(1,32):
        ids=[i for i in range(5) if (mask>>i)&1]
        if _det(tuple(tuple(q[i][j] for j in ids) for i in ids))<0:psd=False;break
    s=tuple(p[i][(i+1)%5] for i in range(5)); S=sum(s);L=sum(p[i][(i+2)%5] for i in range(5))
    opp=tuple((i+3)%5 for i,x in enumerate(s) if x==max(s));slack=tuple(3*S-L-sum(p[i]) for i in opp)
    return FivePointPriceAudit(metric,psd,all(x>=0 for x in slack),S,L,opp,slack,Fraction(49,12)-L)
