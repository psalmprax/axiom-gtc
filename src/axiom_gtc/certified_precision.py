"""Global exact real-arithmetic precision admission for bounded linear chains.

Uses integer/rational matrix coefficients, induced infinity norms and a
Pareto dynamic program. Not a transformer or floating execution proof.
"""
from fractions import Fraction as F
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class Variant:
    name:str
    weight:tuple
    bytes:int

def _matrix(w):
    if type(w) is not tuple or not 1<=len(w)<=64 or any(type(r) is not tuple or not 1<=len(r)<=64 or len(r)!=len(w[0]) or any(type(v) not in (int,F) or abs(v)>2**32 for v in r) for r in w):raise ValueError('matrix contract')
    return tuple(tuple(F(v) for v in r) for r in w)
def norm(w):return max(sum(abs(v) for v in r) for r in w)
def allocate_chain(reference,groups,radius,budget):
    if type(reference) is not tuple or type(groups) is not tuple or not 1<=len(reference)==len(groups)<=16 or type(radius) not in (int,F) or type(budget) not in (int,F) or min(radius,budget)<0:raise ValueError('chain budget')
    m=F(radius);states=[(0,F(0),())];width=None
    for ref,group in zip(reference,groups):
        w=_matrix(ref)
        if width is not None and len(w[0])!=width:raise ValueError('chain shape')
        width=len(w)
        if type(group) is not tuple or not 1<=len(group)<=8:raise ValueError('variant budget')
        candidates=[]
        for p in group:
            if type(p) is not Variant or type(p.bytes) is not int or p.bytes<=0:raise ValueError('variant')
            a=_matrix(p.weight)
            if len(a)!=len(w) or len(a[0])!=len(w[0]):raise ValueError('variant shape')
            delta=norm(tuple(tuple(x-y for x,y in zip(r,s)) for r,s in zip(w,a)))
            for size,e,route in states:
                q=norm(a)*e+delta*m
                candidates.append((size+p.bytes,q,route+(p.name,)))
        m*=norm(w)
        states=[];best=None
        for item in sorted(candidates,key=lambda x:(x[0],x[1],x[2])):
            if best is None or item[1]<best:states.append(item);best=item[1]
        if len(states)>4096:raise ValueError('frontier budget')
    feasible=[p for p in states if p[1]<=budget]
    if not feasible:raise ValueError('no certified choice')
    size,e,route=min(feasible)
    return dict(bytes=size,error=e,routes=route,magnitude=m)
