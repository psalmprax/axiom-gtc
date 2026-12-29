"""Certified affine tensor factors and coherent bounded cross-factor Pauli cuts.

The exact input-frame support is the binary span of original Pauli X masks.
Tensor factors are discovered in that coordinate basis from all local X/Z
actions. This is not a physical-site symmetry assumption. Dense state factors
are evaluated with outward trig bounds and the existing conservative binary64
norm-error ledger. Cross-factor rotations are expanded into all two-product
histories: no branch truncation. No arbitrary universal simulation claim.
"""
from dataclasses import dataclass
import math
import numpy as np
from .continuous_heisenberg import ContinuousProgram,PhaseAngle,certified_trig,_up,_down,_plus,_mul,_neg
from .certified_affine_state import (_half,_mid_radius,_norm_roundoff,_parity,_rotate_components,_add,_prod,_gamma,_ETA)


def _bits(mask):
    while mask:
        q=mask&-mask;mask^=q;yield q.bit_length()-1


def _basis(xs):
    """Echelon elimination tracks coordinates in *original* X masks."""
    rows={};gens=[]
    for x in xs:
        v=x;tag=0
        while v:
            p=v.bit_length()-1
            if p not in rows:
                rows[p]=(v,tag^(1<<len(gens)));gens.append(x);break
            r,t=rows[p];v^=r;tag^=t
    return rows,tuple(gens)


def _coord(x,rows):
    tag=0
    while x:
        k=x.bit_length()-1
        if k not in rows:return None
        r,t=rows[k];x^=r;tag^=t
    return tag


def _local(x,z,rows,gens,basis):
    u=_coord(x,rows)
    if u is None:return None
    v=sum(((g&z).bit_count()&1)<<j for j,g in enumerate(gens))
    phase=((x&z).bit_count()+2*((basis&z).bit_count()&1))&3
    diff=(phase-(u&v).bit_count())&3
    if diff&1:raise ArithmeticError("non-Hermitian coordinate image")
    return u,v,(-1 if diff==2 else 1)


def _partition(rank,supports,limit,ordering):
    groups=[1<<i for i in range(rank)]
    if ordering=="small":
        # Repeated local actions are strong evidence of a shared tensor sector.
        freq={}
        for m in supports:freq[m]=freq.get(m,0)+1
        ordered=sorted(freq,key=lambda m:(m.bit_count(),-freq[m],m))
    elif ordering=="frequent":
        freq={}
        for m in supports:freq[m]=freq.get(m,0)+1
        ordered=sorted(freq,key=lambda m:(-freq[m],m.bit_count(),m))
    else:ordered=supports
    for m in ordered:
        hit=[g for g in groups if g&m]
        joined=sum(hit)
        if joined.bit_count()<=limit:
            groups=[g for g in groups if g not in hit]+([joined] if joined else [])
    return tuple(sorted(groups,key=lambda g:(g&-g).bit_length()))


def _restrict(mask,group):
    return sum(((mask>>q)&1)<<i for i,q in enumerate(group))


def _factor_axes(u,v,groups):
    return tuple((_restrict(u,g),_restrict(v,g)) for g in groups)


@dataclass(frozen=True)
class FactorPlan:
    generators:tuple
    groups:tuple
    # (coordinate X, Z, sign, original angle, group index; -1 scalar, -2 cut).
    rotations:tuple
    cuts:int
    slots:int


def verify_factor_plan(program,plan,basis=0):
    """Independent checks reconstruct exact X, Z action, sign and every cut."""
    try:
        g=tuple(plan.generators);r=len(g);groups=tuple(tuple(s) for s in plan.groups)
        if not isinstance(program,ContinuousProgram) or type(basis)!=int or not 0<=basis<1<<program.n:return False
        if any(type(x)!=int or not 0<x<1<<program.n for x in g):return False
        # Independently reduce all generators (ignore coordinate tags).
        piv={}
        for x in g:
            a=x
            while a:
                p=a.bit_length()-1
                if p not in piv:piv[p]=a;break
                a^=piv[p]
            if not a:return False
        if any(not s for s in groups) or sorted(q for s in groups for q in s)!=list(range(r)):return False
        if len(program.rotations)!=len(plan.rotations):return False
        cuts=0
        for ((x,z),a),(u,v,sign,angle,kind) in zip(program.rotations,plan.rotations):
            if type(u)!=int or type(v)!=int or not 0<=u<1<<r or not 0<=v<1<<r or angle!=a:return False
            xx=0
            for k in _bits(u):xx^=g[k]
            if xx!=x or any(((v>>i)&1)!=((z&b).bit_count()&1) for i,b in enumerate(g)):return False
            # This is the matrix-entry phase on coordinate word 0.
            p=((x&z).bit_count()+2*((basis&z).bit_count()&1)-(u&v).bit_count())%4
            if p&1 or sign!=(-1 if p==2 else 1):return False
            active=[i for i,s in enumerate(groups) if any((u|v)>>q&1 for q in s)]
            needed=active[0] if len(active)==1 else -1 if not active else -2
            if needed!=kind:return False
            cuts+=needed==-2
        return cuts==plan.cuts and plan.slots==(1<<cuts)*sum(1<<len(s) for s in groups)
    except (AttributeError,TypeError,ValueError,ArithmeticError):return False


def discover_factor_plan(program,basis=0,*,max_factor_rank=12,max_branches=64,max_slots=1<<18,max_work=10_000_000):
    if not isinstance(program,ContinuousProgram) or type(basis)!=int or not 0<=basis<1<<program.n:
        raise ValueError("continuous program and valid basis required")
    if type(max_factor_rank)!=int or not 1<=max_factor_rank<=20 or type(max_branches)!=int or not 1<=max_branches<=256:
        raise ValueError("factor/branch cap")
    if type(max_slots)!=int or not 1<=max_slots<=1<<22 or type(max_work)!=int or not 1<=max_work<=100_000_000:
        raise ValueError("slot/work cap")
    rows,gens=_basis(p[0] for p,a in program.rotations);rank=len(gens)
    local=[(*_local(*p,rows,gens,basis),a) for p,a in program.rotations]
    supports=[u|v for u,v,sg,a in local]
    # Avoid greedily privileging gate order; exact full union is one route,
    # then bounded deterministic candidates. All admitted candidates are
    # structurally equivalent, selection uses only work/slot upper bounds.
    limits=sorted({min(max_factor_rank,rank),min(8,max_factor_rank,rank),min(6,max_factor_rank,rank)}-{0})
    candidates={_partition(rank,supports,k,f) for k in limits for f in ("small","frequent","chronological")}
    if rank==0:candidates={()}
    best=None
    for group_masks in candidates:
        groups=tuple(tuple(_bits(m)) for m in group_masks)
        rotations=[];cuts=work=0;sizes=[1<<len(s) for s in groups];ss=sum(sizes)
        for u,v,sg,a in local:
            active=[i for i,m in enumerate(group_masks) if m&(u|v)]
            kind=active[0] if len(active)==1 else -1 if not active else -2
            rotations.append((u,v,sg,a,kind))
            if kind==-2:
                work+=(1<<cuts)*sum(sizes[i] for i in active);cuts+=1
                if 1<<cuts>max_branches:break
            elif kind>=0:work+=(1<<cuts)*sizes[kind]
        if len(rotations)!=len(local) or 1<<cuts>max_branches:continue
        slots=(1<<cuts)*ss
        query=ss*(1<<cuts)*((1<<cuts)+1)//2
        if slots>max_slots or work+query>max_work:continue
        key=(work+query,slots,cuts,group_masks)
        if best is None or key<best[0]:best=(key,FactorPlan(gens,groups,tuple(rotations),cuts,slots))
    if best is None:return None
    plan=best[1]
    if not verify_factor_plan(program,plan,basis):raise ArithmeticError("factor certificate")
    return plan


_ZERO=(0.,0.);_ONE=(1.,1.)
def _cadd(a,b):return _plus(a[0],b[0]),_plus(a[1],b[1])
def _cmul(a,b):return _plus(_mul(a[0],b[0]),_neg(_mul(a[1],b[1]))),_plus(_mul(a[0],b[1]),_mul(a[1],b[0]))
def _conj(a):return a[0],_neg(a[1])

@dataclass
class _Vector:
    data:np.ndarray
    error:float


def _apply_pauli(vec,u,v,phase):
    n=len(vec.data);idx=np.arange(n,dtype=np.uint64);src=idx^np.uint64(u)
    sg=1-2*_parity(src,v)
    r,i=_rotate_components(vec.data.real[src],vec.data.imag[src],phase,sg)
    # Construct exact complex from two float arrays, not r+1j*i (possible underflow).
    a=np.empty(n,np.complex128);a.real=r;a.imag=i
    return _Vector(a,vec.error)


def _local_rotation(vec,u,v,c,s,dc,ds):
    p=_apply_pauli(vec,u,v,(u&v).bit_count()-1)
    a=np.empty(len(vec.data),np.complex128)
    a.real=np.add(np.multiply(c,vec.data.real),np.multiply(s,p.data.real))
    a.imag=np.add(np.multiply(c,vec.data.imag),np.multiply(s,p.data.imag))
    error=_norm_roundoff(vec.error,c,s,dc,ds,len(a))
    return _Vector(a,error)


def _overlap(a,b,u,v):
    # All local histories are exact unitary images of normalized |0>.
    p=_apply_pauli(b,u,v,(u&v).bit_count())
    ans=np.vdot(a.data,p.data);n=len(a.data)
    aa=_add(1.,a.error);bb=_add(1.,b.error)
    # Worst-order binary64 roundoff in complex products and reductions.
    numeric=_add(_prod(_gamma(16*n+16),_prod(aa,bb)),_prod(128.*n,_ETA))
    radius=_add(_add(_add(a.error,b.error),_prod(a.error,b.error)),numeric)
    return ((_down(float(ans.real)-radius),_up(float(ans.real)+radius)),
            (_down(float(ans.imag)-radius),_up(float(ans.imag)+radius)))


@dataclass
class FactoredState:
    program:ContinuousProgram
    basis:int
    plan:FactorPlan|None
    branches:tuple
    work:int
    max_work:int
    refusal:str|None=None

    def expectation(self,x,z=0,*,tolerance=1e-8):
        if not math.isfinite(tolerance) or not 0<=tolerance<=2:raise ValueError("tolerance")
        p,sg=self.program.observable(x,z)
        if self.refusal:return dict(admitted=False,reason=self.refusal,lower=-1.,upper=1.,estimate=0.,diameter=2.,route="factored_affine")
        rows,gens=_basis(self.plan.generators)
        local=_local(*p,rows,gens,self.basis)
        if local is None:
            return dict(admitted=True,lower=0.,upper=0.,estimate=0.,diameter=0.,route="factored_affine",exact_support_zero=True)
        u,v,sign=local;axes=_factor_axes(u,v,self.plan.groups)
        total=_ZERO;cache={};work=0
        for i,(ci,va) in enumerate(self.branches):
            for j in range(i,len(self.branches)):
                cj,vb=self.branches[j];c=_cmul(_conj(ci),cj)
                for a,b,(xq,zq) in zip(va,vb,axes):
                    key=(id(a),id(b),xq,zq)
                    if key not in cache:
                        work+=len(a.data)
                        if work>self.max_work:return dict(admitted=False,reason="query work cap",lower=-1.,upper=1.,estimate=0.,diameter=2.,route="factored_affine")
                        cache[key]=_overlap(a,b,xq,zq)
                    c=_cmul(c,cache[key])
                total=_plus(total,c[0] if i==j else _mul((2.,2.),c[0]))
        if sign*sg<0:total=_neg(total)
        lo,hi=max(-1.,total[0]),min(1.,total[1])
        if lo>hi:raise ArithmeticError("empty physical expectation")
        width=_up(hi-lo) if lo!=hi else 0.
        return dict(admitted=width<=tolerance,lower=lo,upper=hi,estimate=lo+(hi-lo)/2,diameter=width,
                    route="factored_affine",overlap_work=work,overlap_cache=len(cache))


def prepare_factored_affine(program,*,basis=0,max_factor_rank=12,max_branches=64,max_slots=1<<18,max_work=10_000_000):
    plan=discover_factor_plan(program,basis,max_factor_rank=max_factor_rank,max_branches=max_branches,max_slots=max_slots,max_work=max_work)
    if plan is None:return FactoredState(program,basis,None,(),0,max_work,"factor/branch/work cap")
    vecs=[]
    for g in plan.groups:
        a=np.zeros(1<<len(g),np.complex128);a[0]=1;vecs.append(_Vector(a,0.))
    branches=[((_ONE,_ZERO),tuple(vecs))];work=0
    for u,v,sign,angle,kind in plan.rotations:
        if kind==-1:continue # common global phase of every history
        a=angle if sign>0 else -angle
        C,S=certified_trig(_half(a))
        axes=_factor_axes(u,v,plan.groups)
        if kind>=0:
            c,dc=_mid_radius(C);s,ds=_mid_radius(S)
            new=[]
            for coef,vecs in branches:
                z=list(vecs);xq,zq=axes[kind];work+=len(z[kind].data)
                z[kind]=_local_rotation(z[kind],xq,zq,c,s,dc,ds)
                new.append((coef,tuple(z)))
            branches=new
        else:
            new=[]
            for coef,vecs in branches:
                new.append((_cmul(coef,(C,_ZERO)),vecs))
                z=[]
                for vec,(xq,zq) in zip(vecs,axes):
                    if xq|zq:
                        work+=len(vec.data);z.append(_apply_pauli(vec,xq,zq,(xq&zq).bit_count()))
                    else:z.append(vec)
                new.append((_cmul(coef,(_ZERO,_neg(S))),tuple(z)))
            branches=new
        if work>max_work:raise ArithmeticError("plan work certificate violated")
    if len(branches)!=(1<<plan.cuts):raise ArithmeticError("cut history count")
    return FactoredState(program,basis,plan,tuple(branches),work,max_work)


def certified_query_slice(program,x,z,*,max_checks=2_000_000):
    """Exact backwards operator cone; preserve expectation, not whole state.

    A removed axis must commute with the readout and every later retained
    axis. Therefore it commutes with every Pauli reachable by backward
    conjugation, including all products and signs. No numerical pruning.
    """
    if not isinstance(program,ContinuousProgram) or type(max_checks)!=int or not 1<=max_checks<=10_000_000:
        raise ValueError("query slice domain")
    from .continuous_heisenberg import _symp,_causal_rotations
    p,_=program.observable(x,z);retained=[];checks=0
    for axis,angle in reversed(program.rotations):
        # Independent direct generator check, not the existing echelon cone.
        active=False
        for other in (p,*(a for a,_ in retained)):
            checks+=1
            if checks>max_checks:
                return program,dict(skipped=0,checks=checks,budget_fallback=True)
            if _symp(axis,other):active=True;break
        if active:retained.append((axis,angle))
    rot=tuple(reversed(retained))
    reference,stats=_causal_rotations(program.rotations,p,program.n,budget=max_checks)
    if not stats['cone_budget_fallback'] and rot!=reference:raise ArithmeticError("independent cone mismatch")
    sliced=ContinuousProgram(program.n,rot,program.ximages,program.zimages,program.cliffords,program.original_rotations)
    return sliced,dict(skipped=len(program.rotations)-len(rot),checks=checks,budget_fallback=False)


def expectation_query_factored(program,x,z=0,*,basis=0,tolerance=1e-8,max_factor_rank=12,max_branches=64,max_slots=1<<18,max_work=10_000_000):
    """Per-readout exact cone followed by certified affine tensor route."""
    sliced,stats=certified_query_slice(program,x,z)
    state=prepare_factored_affine(sliced,basis=basis,max_factor_rank=max_factor_rank,max_branches=max_branches,max_slots=max_slots,max_work=max_work)
    result=state.expectation(x,z,tolerance=tolerance)
    return {**result,**stats,"route":"query_factored_affine","retained_rotations":len(sliced.rotations),
            "rank":len(state.plan.generators) if state.plan else None,
            "cuts":state.plan.cuts if state.plan else None,
            "declared_slots":state.plan.slots if state.plan else 0}
