"""Exact causal-prefix separator and bounded suffix expectation recurrence.

Before any selected cut, disjoint supports imply a tensor product of small
states. Cache their full Pauli expectation tables with directed intervals.
Evaluate the remaining observable by depth-first signed affine recurrence.
No amplitude truncation, approximate product assumption, or external spill.
"""
from collections import OrderedDict
import math
from .continuous_heisenberg import (
    compile_continuous, certified_trig, _prefix_spaces, _reduce, _quotient,
    _symp, _multiply_i, _mul, _plus, _neg, _up, ONE, ZERO, NEGONE,
)
from .joint_observable_compiler import joint_observable_slice


class WorkBudgetExceeded(Exception):
    pass


def _partition_cut(rot, obs, cap):
    active=obs[0]|obs[1]
    for (x,z),_ in rot:active|=x|z
    groups=[1<<i for i in range(active.bit_length()) if active>>i&1]
    nr=len(rot);best=None
    for i,((x,z),_) in enumerate(rot,1):
        mask=x|z
        merged=mask
        next_groups=[]
        for g in groups:
            if g&mask:merged|=g
            else:next_groups.append(g)
        groups=next_groups+[merged]
        if merged.bit_count()>3:break  # Component sizes can only increase.
        table=2*sum(4**g.bit_count() for g in groups)
        reserved=table+6*(nr-i)+32
        if reserved<=cap:best=(i,tuple(sorted(groups)),table,reserved)
    return best


def _compress(mask, wires):
    return sum(((mask>>q)&1)<<i for i,q in enumerate(wires))


def certified_separator_expectation(n, program, obs, *, basis=0,
        coefficient_cap=512, max_flops=10000000, tolerance=1e-6):
    if (type(n) is not int or not 1<=n<=256 or type(basis) is not int
            or not 0<=basis<1<<n or len(program)>10000):
        raise ValueError("separator scope")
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
    cut=_partition_cut(rot,readout,coefficient_cap)
    if cut is None or nr-cut[0]>256:
        return {'admitted':False,'lower':-1.,'upper':1.,'reason':'no bounded prefix separator',
                'estimated_flops':0,'peak_coefficient_slots':0,'retained_rotations':nr}
    stop,groups,table_slots,reserved=cut
    max_cache=(coefficient_cap-reserved)//2
    work=prefix_work=hits=misses=pruned=peak=0
    cache=OrderedDict();tables=[]

    def charge(k):
        nonlocal work
        if work+k>max_flops:raise WorkBudgetExceeded
        work+=k

    def receipt():
        return dict(estimated_flops=work,prefix_work=prefix_work,
                    peak_coefficient_slots=reserved+2*peak,
                    cache_capacity=max_cache,cache_hits=hits,cache_misses=misses,
                    reachability_pruned=pruned,retained_rotations=nr,
                    prefix_rotations=stop,component_sizes=[g.bit_count() for g in groups],
                    table_slots=table_slots,route='exact_causal_prefix_separator')

    try:
        # Construct independent exact expectation tables, updating disjoint
        # anticommuting Pauli pairs simultaneously in place.
        for group in groups:
            wires=tuple(i for i in range(group.bit_length()) if group>>i&1)
            k=len(wires);size=1<<k;local_basis=_compress(basis,wires)
            table=[ZERO]*(size*size)
            for z in range(size):table[z*size]=NEGONE if (z&local_basis).bit_count()&1 else ONE
            for (x,z),a in rot[:stop]:
                if not (x|z)&group:continue
                if (x|z)&~group:raise ArithmeticError("separator support")
                axis=(_compress(x,wires),_compress(z,wires));C,S=certified_trig(a)
                for idx in range(size*size):
                    p=(idx%size,idx//size)
                    if not _symp(axis,p):continue
                    q,sg=_multiply_i(axis,p);other=q[0]+q[1]*size
                    if idx>=other:continue
                    # f(P,Q) is antisymmetric on each two-dimensional pair.
                    q2,sg2=_multiply_i(axis,q)
                    if q2!=p or sg2!=-sg:raise ArithmeticError("Pauli pair identity")
                    charge(64);prefix_work=work
                    v,w=table[idx],table[other]
                    table[idx]=_plus(_mul(v,C),_mul(w,S) if sg==1 else _neg(_mul(w,S)))
                    table[other]=_plus(_mul(w,C),_mul(v,S) if sg2==1 else _neg(_mul(v,S)))
            tables.append((group,wires,size,table))
        prefix_work=work
        trig=tuple(certified_trig(a) for _,a in rot[stop:])
        spaces=_prefix_spaces(rot);ordered=tuple(tuple(sorted(s.items())) for s in spaces)

        def visit(i,p):
            nonlocal hits,misses,pruned,peak
            if _reduce(p[0],spaces[i]):
                pruned+=1
                return ZERO
            p,s=_quotient(p,spaces[i],basis,ordered[i])
            key=(i,p)
            if key in cache:
                hits+=1;v=cache[key];cache.move_to_end(key)
                return v if s==1 else _neg(v)
            charge(32);misses+=1
            if i==stop:
                v=ONE
                for group,wires,size,table in tables:
                    if not (p[0]|p[1])&group:continue
                    local=table[_compress(p[0],wires)+_compress(p[1],wires)*size]
                    charge(8);v=_mul(v,local)
                    if v==ZERO:break
            else:
                axis,_=rot[i-1]
                if not _symp(axis,p):v=visit(i-1,p)
                else:
                    C,S=trig[i-1-stop]
                    q,phase=_multiply_i(axis,p)
                    v=_mul(visit(i-1,p),C)
                    w=_mul(visit(i-1,q),S)
                    v=_plus(v,w if phase==1 else _neg(w))
            if max_cache:
                if len(cache)>=max_cache:cache.popitem(last=False)
                cache[key]=v;peak=max(peak,len(cache))
            return v if s==1 else _neg(v)

        v=visit(nr,readout)
    except WorkBudgetExceeded:
        return dict(admitted=False,lower=-1.,upper=1.,reason='arithmetic budget',**receipt())
    if sign<0:v=_neg(v)
    lo=max(-1.,v[0]);hi=min(1.,v[1])
    if lo>hi:raise ArithmeticError("empty physical interval")
    width=_up(hi-lo) if lo!=hi else 0.
    return dict(admitted=width<=tolerance,lower=lo,upper=hi,estimate=lo+(hi-lo)/2,
                diameter=width,**receipt())
