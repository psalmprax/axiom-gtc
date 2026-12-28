"""Structured repeated plaquette virtual widths, not arbitrary-state simulation.

The exact global GF(2) reference below is independent of connected-component
factorization; the latter's integer polynomial certificate must match it.
Only a bounded 23-observable, 16-shared-angle phase family is supported.
"""
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from .factored_phase_graph_r32 import compile_factor_graph,verify_graph,product

@dataclass(frozen=True)
class WidePhasePlan:
    n:int
    masks:tuple
    angle_ids:tuple
    observables:tuple
    polynomials:tuple
    angle_count:int=16

def geometry(n):
    if type(n) is not int or n<64 or n>4096 or n%64:raise ValueError('repeated plaquette width must be a multiple of 64, at most 4096')
    blocks=n//4
    masks=tuple(1<<j for j in range(n))+tuple((1<<(4*b+j))|(1<<(4*b+(j+1)%4)) for b in range(blocks) for j in range(4))+tuple((1<<(4*b+3))|(1<<(4*((b+1)%blocks))) for b in range(blocks))
    ids=tuple(j%8 for j in range(n))+tuple(8+(4*b+j)%8 for b in range(blocks) for j in range(4))+tuple(8+b%8 for b in range(blocks))
    obs=tuple((1<<(9*j),0) for j in range(8))+tuple((1<<(9*j),1<<(9*j)) for j in range(8))+tuple(((1<<(4*b))|(1<<(4*b+2))|(1<<(4*(b+blocks//2)))|(1<<(4*(b+blocks//2)+2)),0) for b in range(6))+(((1<<n)-1,0),)
    return masks,ids,obs

def _global_ref(masks,ids,x,z):
    # Independent global elimination. Tags record which of the active
    # original generators produce each pivot. Rank/nullspace exact in GF(2).
    active=[j for j,m in enumerate(masks) if (m&x).bit_count()&1]
    pivots={};kernel=[]
    for i,j in enumerate(active):
        v=masks[j];tag=1<<i
        while v:
            k=v.bit_length()-1
            if k not in pivots:pivots[k]=(v,tag);break
            q,c=pivots[k];v^=q;tag^=c
        if not v:kernel.append(tag)
    v=z;tag=0
    while v:
        k=v.bit_length()-1
        if k not in pivots:return {},len(kernel)
        q,c=pivots[k];v^=q;tag^=c
    if len(kernel)>16:raise ValueError('global certificate nullity cap')
    poly=defaultdict(int)
    # Gray traversal enumerates all independent kernel words; no amplitude array.
    word=tag;prev=0
    for a in range(1<<len(kernel)):
        gray=a^(a>>1)
        if a:word^=kernel[(gray^prev).bit_length()-1]
        prev=gray
        exp=tuple(sorted(2*ids[j]+(0 if word>>i&1 else 1) for i,j in enumerate(active)))
        sign=((x&z).bit_count()+word.bit_count())%4
        if sign not in (0,2):raise ArithmeticError('non-Hermitian global character')
        poly[exp]+=1 if sign==0 else -1
    return {k:v for k,v in poly.items() if v},len(kernel)

def make_wide_plan(n):
    masks,ids,obs=geometry(n);rows=[_global_ref(masks,ids,x,z) for x,z in obs]
    return WidePhasePlan(n,masks,ids,obs,tuple(p for p,r in rows)),tuple(r for p,r in rows)

def verify_scaled_identity(base,candidate):
    if candidate.n%base.n:raise ValueError('width ratio')
    if candidate.polynomials[:-1]!=base.polynomials[:-1]:raise ArithmeticError('local feature identity')
    k=candidate.n//base.n;value={():1};power=base.polynomials[-1]
    while k:
        if k&1:value=product(value,power)
        k//=2
        if k:power=product(power,power)
    if value!=candidate.polynomials[-1]:raise ArithmeticError('global feature power identity')
    return True

def evaluate_reference(plan,a,upstream=None):
    """Independent direct monomial/power evaluation with division-free VJP."""
    from collections import Counter
    a=np.asarray(a,float);f=np.stack((np.sin(a),np.cos(a)),axis=2).reshape(len(a),-1)
    out=np.zeros((len(a),len(plan.observables)));g=np.zeros_like(f) if upstream is not None else None
    for j,p in enumerate(plan.polynomials):
        for mon,c in p.items():
            cnt=Counter(mon);keys=list(cnt);powers=[f[:,i]**cnt[i] for i in keys]
            pref=[np.ones(len(a))]
            for v in powers:pref.append(pref[-1]*v)
            out[:,j]+=c*pref[-1]
            if g is not None:
                suffix=np.ones(len(a))
                for i in range(len(keys)-1,-1,-1):
                    k=keys[i];g[:,k]+=c*upstream[:,j]*cnt[k]*(f[:,k]**(cnt[k]-1))*pref[i]*suffix;suffix*=powers[i]
    if g is None:return out
    return out,g[:,::2]*f[:,1::2]-g[:,1::2]*f[:,::2]
