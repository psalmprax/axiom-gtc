"""Bounded depth-first Pauli recurrence for one expectation.

No statevector, coefficient truncation, or external coefficient storage.
The exact signed prefix quotient canonicalizes equivalent subqueries;
a fixed LRU holds only certified scalar intervals. Work counts conservatively
charge interval arithmetic, not symbolic GF(2) planning or trig preparation.
"""
from collections import OrderedDict
import math
from .continuous_heisenberg import (
    compile_continuous, certified_trig, _prefix_spaces, _reduce, _quotient,
    _symp, _multiply_i, _mul, _plus, _neg, _up, ONE, ZERO,
)
from .joint_observable_compiler import joint_observable_slice


class WorkBudgetExceeded(Exception):
    pass


def certified_recursive_expectation(n, program, obs, *, basis=0,
        coefficient_cap=512, max_flops=10000000, tolerance=1e-6):
    if (type(n) is not int or not 1<=n<=256 or type(basis) is not int
            or not 0<=basis<1<<n or len(program)>10000):
        raise ValueError("recursive scope")
    if type(coefficient_cap) is not int or not 1<=coefficient_cap<=1<<20:
        raise ValueError("coefficient cap")
    if type(max_flops) is not int or not 1<=max_flops<=100000000:
        raise ValueError("work cap")
    if type(tolerance) not in (int,float) or not math.isfinite(tolerance) or not 0<=tolerance<=2:
        raise ValueError("tolerance")
    normalized=[('CX',*r[1:]) if isinstance(r,(tuple,list)) and r and r[0]=='CNOT' else r for r in program]
    compiled=compile_continuous(n,normalized)
    cone=joint_observable_slice(compiled,[obs])
    readout,sign=cone['readouts'][0];rot=cone['rotations'];nr=len(rot)
    # Reserve four trig interval endpoints and two saved scalar interval
    # endpoints per stack frame, plus 32 arithmetic temporaries. Two
    # additional coefficient slots per cached interval; no large arrays.
    reserved=6*nr+32
    if nr>256 or reserved>coefficient_cap:
        return {'admitted':False,'lower':-1.,'upper':1.,'reason':'stack/constant coefficient cap',
                'estimated_flops':0,'peak_coefficient_slots':0,'retained_rotations':nr}
    max_cache=(coefficient_cap-reserved)//2
    trig=tuple(certified_trig(a) for _,a in rot)
    spaces=_prefix_spaces(rot);ordered=tuple(tuple(sorted(s.items())) for s in spaces)
    cache=OrderedDict();hits=misses=pruned=peak=0

    def visit(i,p):
        nonlocal hits,misses,pruned,peak
        if _reduce(p[0],spaces[i]):
            pruned+=1
            return ZERO
        p,s=_quotient(p,spaces[i],basis,ordered[i])
        k=(i,p)
        if k in cache:
            hits+=1;v=cache[k];cache.move_to_end(k)
            return v if s==1 else _neg(v)
        if 32*(misses+1)>max_flops:
            raise WorkBudgetExceeded
        misses+=1
        if not i:
            v=ONE
        else:
            axis,_=rot[i-1]
            if not _symp(axis,p):
                v=visit(i-1,p)
            else:
                C,S=trig[i-1]
                q,phase=_multiply_i(axis,p)
                # Retain exactly one partial result while the second descends.
                v=_mul(visit(i-1,p),C)
                w=_mul(visit(i-1,q),S)
                v=_plus(v,w if phase==1 else _neg(w))
        if max_cache:
            if len(cache)>=max_cache:cache.popitem(last=False)
            cache[k]=v;peak=max(peak,len(cache))
        return v if s==1 else _neg(v)

    def receipt():
        return dict(estimated_flops=32*misses,peak_coefficient_slots=reserved+2*peak,
                    cache_capacity=max_cache,cache_hits=hits,cache_misses=misses,
                    reachability_pruned=pruned,retained_rotations=nr,
                    route='exact_bounded_pauli_recursion')
    try:
        v=visit(nr,readout)
    except WorkBudgetExceeded:
        return dict(admitted=False,lower=-1.,upper=1.,reason='arithmetic budget',**receipt())
    if sign<0:v=_neg(v)
    lo=max(-1.,v[0]);hi=min(1.,v[1])
    if lo>hi:raise ArithmeticError("empty physical interval")
    width=_up(hi-lo) if lo!=hi else 0.
    return dict(admitted=width<=tolerance,lower=lo,upper=hi,estimate=lo+(hi-lo)/2,
                diameter=width,**receipt())


def pareto_receipts(routes, *, coefficient_cap=512, max_flops=10000000,
                    tolerance=1e-6):
    """Descriptive front on completed same-workload receipts, not an executor.

    Compare elapsed wall time, logical coefficient peak, and certified width.
    Scalar arithmetic and tensor planner estimates are different proxies: enforce
    per-route work caps but do not use those estimates to dominate another model.
    No extra work to choose a route at runtime, no automatic promotion. Callers
    must independently establish reference validity and matched timing protocol.
    """
    admitted={}
    for name,r in routes.items():
        peak=r.get('peak_coefficient_slots',r.get('peak_slots'))
        flops=r.get('estimated_flops')
        diameter=r.get('diameter')
        elapsed=r.get('elapsed')
        if not r.get('admitted') or any(type(v) not in (int,float) or not math.isfinite(v)
                                        for v in (peak,flops,diameter,elapsed)):
            continue
        if not (0<=peak<=coefficient_cap and 0<=flops<=max_flops
                and 0<=diameter<=tolerance and 0<=elapsed):
            continue
        admitted[name]=(elapsed,peak,diameter)
    return tuple(name for name,metrics in admitted.items() if not any(
        all(a<=b for a,b in zip(other,metrics)) and any(a<b for a,b in zip(other,metrics))
        for rival,other in admitted.items() if name!=rival))
