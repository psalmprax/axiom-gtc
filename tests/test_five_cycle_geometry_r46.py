import itertools
from dataclasses import replace
from fractions import Fraction
from math import prod
import numpy as np
import pytest
from axiom_gtc.five_cycle_geometry import five_cycle_rank_bounds, plan_cycle_trace, execute_cycle_trace, verify_cycle_trace_plan
from axiom_gtc.tensor import Tensor, contract


def independent_reference(ms,q):
    return sum(prod(int(ms[i][x[(i-1)%5],x[i]]) for i in range(5)) for x in itertools.product(*(range(d) for d in q)))


def independently_minimum(q):
    # Independent DP over cyclic contiguous intervals, final split is dot.
    def mm(st,n):
        if n==1:return 0
        return min(mm(st,k)+mm((st+k)%5,n-k)+q[(st-1)%5]*q[(st+k-1)%5]*q[(st+n-1)%5] for k in range(1,n))
    return min(mm(st,k)+mm((st+k)%5,5-k)+q[(st-1)%5]*q[(st+k-1)%5] for st in range(5) for k in range(1,5))


def test_exact_bounds_and_cut():
    for q in itertools.product(range(1,5),repeat=5):
        b=five_cycle_rank_bounds(q)
        cuts=max(prod(q[i] for i in range(5) if ((s>>i)^(s>>((i+1)%5)))&1) for s in range(32))
        assert b.flattening_lower == cuts
        assert b.lower_power12 <= b.upper_power12
        assert b.finite_rank_lower**12 >= b.lower_power12
        assert (b.finite_rank_lower-1)**12 < b.lower_power12
        assert b.finite_rank_lower <= b.finite_rank_naive_upper
    for n in range(1,64):
        b=five_cycle_rank_bounds((n,)*5)
        assert b.lower_power12 == b.upper_power12 == n**49
    assert five_cycle_rank_bounds((2,)*5).finite_rank_lower==17
    assert five_cycle_rank_bounds((1,2,3,4,5)).lower_power12==five_cycle_rank_bounds((1,2,3,4,5)).upper_power12


def test_dp_and_exact_trace():
    rng=np.random.default_rng(413)
    for q in itertools.product(range(1,4),repeat=5):
        m=tuple(rng.integers(-3,4,(q[(i-1)%5],q[i]),dtype=np.int64) for i in range(5))
        p=plan_cycle_trace(q)
        assert p.multiplications==independently_minimum(q)
        assert verify_cycle_trace_plan(p)
        assert int(execute_cycle_trace(m,p))==independent_reference(m,q)
        assert int(execute_cycle_trace(m,p))==int(np.trace(np.linalg.multi_dot(m)))


def test_existing_tensor_exact_reference():
    rng=np.random.default_rng(414)
    for q in [(2,2,2,2,2),(2,3,1,3,2),(1,3,4,2,4)]:
        m=tuple(rng.integers(-5,6,(q[(i-1)%5],q[i]),dtype=np.int64) for i in range(5))
        t=[Tensor(a.shape,tuple(map(int,a.flat))) for a in m]
        p=t[0]
        for b in t[1:-1]:p=contract(p,b,(1,),(0,))
        ref=contract(p,t[-1],(0,1),(1,0)).data[0]
        assert int(execute_cycle_trace(m,plan_cycle_trace(q)))==ref


def test_rejection_and_nonconjugate():
    q=(2,)*5;p=plan_cycle_trace(q)
    assert plan_cycle_trace(q,max_multiplications=p.multiplications-1) is None
    assert plan_cycle_trace(q,max_intermediate_elements=1) is None
    m=tuple(np.ones((2,2),dtype=np.int64) for _ in range(5))
    with pytest.raises(ValueError):execute_cycle_trace(m,replace(p,multiplications=0))
    with pytest.raises(OverflowError):execute_cycle_trace((m[0]*2**60,)+m[1:],p)
    cm=tuple((a+1j*a).astype(np.complex128) for a in m)
    assert execute_cycle_trace(cm,p)==np.trace(np.linalg.multi_dot(cm))
    assert execute_cycle_trace(cm,p).imag!=0
    with pytest.raises(ValueError):five_cycle_rank_bounds((2,2,2,2,False))


def test_exact_geometry_witness_and_old_relaxation_counterexample():
    from axiom_gtc.five_cycle_geometry import audit_five_point_price_matrix
    # Paper's planar extremizer with repeated labels A,A,B,B,C.
    groups=(0,0,1,1,2)
    def d(a,b):return Fraction(0) if a==b else Fraction(35,36) if {a,b}=={0,1} else Fraction(7,12)
    p=tuple(tuple(d(a,b) for b in groups) for a in groups)
    audit=audit_five_point_price_matrix(p)
    assert audit.pseudometric and audit.psd_sufficient_for_copositive and audit.selection_inequality
    assert audit.diagonals==Fraction(49,12) and audit.bound_slack==0
    # Older 25/6 relaxation allows this exact metric and PSD matrix; the CAT(0)
    # selection condition rejects it, demonstrating an actual filtering gain.
    p=tuple(tuple(Fraction(0) if i==j else Fraction(5,12) if (i-j)%5 in (1,4) else Fraction(5,6) for j in range(5)) for i in range(5))
    audit=audit_five_point_price_matrix(p)
    assert audit.pseudometric and audit.psd_sufficient_for_copositive
    assert not audit.selection_inequality and audit.diagonals==Fraction(25,6)
    assert audit.bound_slack==Fraction(-1,12) and max(audit.selection_slack)==Fraction(-5,12)


def test_cap_tradeoff():
    q=(2,2,3,13,7);best=plan_cycle_trace(q);bounded=plan_cycle_trace(q,max_intermediate_elements=27)
    assert (best.multiplications,best.peak_intermediate_elements)==(276,32)
    assert (bounded.multiplications,bounded.peak_intermediate_elements)==(331,27)
    assert plan_cycle_trace(q,max_intermediate_elements=26) is None
    ms=tuple(np.arange(q[(i-1)%5]*q[i],dtype=np.int64).reshape(q[(i-1)%5],q[i])%3 for i in range(5))
    assert execute_cycle_trace(ms,bounded)==execute_cycle_trace(ms,best)
