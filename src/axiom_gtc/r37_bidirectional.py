"""Proof-guided shared-cut observable contraction.

The circuit is transported to its Clifford input frame, and the union of
observable-specific exact symplectic cones is retained. A cut is selected
without target values. Its prefix uses a certified affine state; its suffix
uses exact (untruncated) interval Pauli propagation. Repeated local Pauli
correlations share a Walsh transform. No full-unitary/state claim.
"""
from dataclasses import dataclass
from functools import lru_cache
import ctypes as C
from pathlib import Path
import math
import numpy as np
from .continuous_heisenberg import (
    ContinuousProgram,Pauli,ONE,NEGONE,ZERO,_prefix_spaces,_reduce,_quotient,
    _symp,_multiply_i,_add_term,_mul,_plus,_neg,_up,_down,certified_trig,
)
from .certified_affine_state import (
    prepare_affine,_local_pauli,_support,_add,_prod,_gamma,_ETA,
)

def _identity_program(n,rot):
    return ContinuousProgram(n,tuple(rot),tuple(Pauli(1<<j,0) for j in range(n)),
                             tuple(Pauli(0,1<<j) for j in range(n)),0,len(rot))

def _cone_union(rot,obs,n,budget=2_000_000):
    mask=(1<<n)-1;keep=set();checks=0
    for p in obs:
        basis={}
        def add(q):
            v=q[0]|(q[1]<<n)
            while v:
                k=v.bit_length()-1
                if k not in basis:basis[k]=v;return
                v^=basis[k]
        add(p)
        for i in range(len(rot)-1,-1,-1):
            q=rot[i][0];active=False
            for v in basis.values():
                checks+=1
                if checks>budget:return tuple(rot),checks,True
                if _symp(q,(v&mask,v>>n)):active=True;break
            if active:keep.add(i);add(q)
    return tuple(v for i,v in enumerate(rot) if i in keep),checks,False

def _compress(vals,rows,basis):
    out={};ordered=tuple(sorted(rows.items()))
    for p,v in vals.items():
        if _reduce(p[0],rows):continue
        q,s=_quotient(p,rows,basis,ordered)
        _add_term(out,q,v if s==1 else _neg(v))
    return out

def _step(vals,axis,angle,rows,basis):
    C,S=certified_trig(angle);out={};work=0
    for p,v in vals.items():
        work+=1
        if not _symp(axis,p):_add_term(out,p,v);continue
        _add_term(out,p,_mul(v,C));q,s=_multiply_i(axis,p);c=_mul(v,S)
        _add_term(out,q,c if s==1 else _neg(c));work+=1
    return _compress(out,rows,basis),work

def _cost(cut,rank,values,tail):
    size=1<<rank;byx={}
    for v in values:
        for x,z in v:byx.setdefault(x,set()).add(z)
    # cost units are explicit coefficient operations, not wall-clock seconds.
    contraction=sum(size*min(len(z),rank+2) for z in byx.values())
    prefix=2*cut*size
    return prefix+tail+contraction,prefix,contraction,sum(map(len,byx.values()))

@dataclass
class CutPlan:
    prefix:ContinuousProgram
    values:tuple
    cut:int
    rank:int
    estimate:int
    estimated_prefix_work:int
    estimated_contraction_work:int
    estimated_unique_correlations:int
    planning_work:int
    selected_tail_work:int
    peak_tail_terms:int
    cone_checks:int
    original_rotations:int
    retained_rotations:int
    cuts_scored:int
    plan_stop:str
    basis:int

def plan(program,observables,*,basis=0,max_coefficients=4096,max_terms=4096,
         max_batch_terms=100000,max_plan_work=3_000_000,max_execute_work=10_000_000):
    if not isinstance(program,ContinuousProgram) or not observables or len(observables)>4096:
        raise ValueError("compiled program and bounded observable batch required")
    if type(basis) is not int or not 0<=basis<1<<program.n:raise ValueError("basis")
    if any(type(x) is not int or x<1 for x in (max_coefficients,max_terms,max_batch_terms,max_plan_work,max_execute_work)):
        raise ValueError("positive resource caps")
    if max_coefficients>1<<20 or max_terms>1_000_000 or max_batch_terms>1_000_000 or max_plan_work>100_000_000 or max_execute_work>100_000_000:
        raise ValueError("resource cap out of range")
    mapped=[program.observable(x,z) for x,z in observables]
    rot,checks,cone_fallback=_cone_union(program.rotations,[x for x,s in mapped],program.n)
    spaces=_prefix_spaces(rot);values=[_compress({p:ONE if s==1 else NEGONE},spaces[-1],basis) for p,s in mapped]
    best=None;work=0;peak=sum(map(len,values));scored=0;reason="all cuts"
    if peak>max_batch_terms:return None,dict(reason="initial tail coefficient budget",planning_work=0,peak_tail_terms=peak,cone_checks=checks)
    for cut in range(len(rot),-1,-1):
        rank=len(spaces[cut]);size=1<<rank
        if size<=max_coefficients:
            cost,pre,con,unique=_cost(cut,rank,values,work);scored+=1
            if pre+con<=max_execute_work and (best is None or (cost,size,cut)<best[0]):
                best=((cost,size,cut),tuple(v.copy() for v in values),work,rank,pre,con,unique)
        if cut==0:break
        if best is not None and work>=best[0][0]:
            reason="monotone tail lower bound";break
        axis,a=rot[cut-1];new=[];total=0
        for v in values:
            if work+2*len(v)>max_plan_work:
                reason="planning budget";break
            q,c=_step(v,axis,a,spaces[cut-1],basis);work+=c;total+=len(q)
            if len(q)>max_terms or total>max_batch_terms:
                reason="tail coefficient budget";break
            new.append(q)
        if len(new)!=len(values):break
        values=new;peak=max(peak,total)
    if best is None:return None,dict(reason=reason,planning_work=work,peak_tail_terms=peak,cone_checks=checks)
    (estimate,size,cut),vals,tail,rank,pre,con,unique=best
    p=CutPlan(_identity_program(program.n,rot[:cut]),vals,cut,rank,estimate,pre,con,unique,
              work,tail,peak,checks,len(program.rotations),len(rot),scored,
              reason+(" (cone budget fallback)" if cone_fallback else ""),basis)
    return p,None

def _fwht(vals):
    a=vals.copy();step=1
    while step<len(a):
        rows=a.reshape(-1,2*step);u=rows[:,:step].copy();v=rows[:,step:].copy()
        rows[:,:step]=u+v;rows[:,step:]=u-v;step*=2
    return a

@lru_cache(maxsize=4)
def _load_native(path):
    lib=C.CDLL(str(Path(path).resolve()));fn=lib.gtc_r37_correlations
    fn.argtypes=[C.c_size_t,C.c_size_t]+[C.c_void_p]*7;fn.restype=C.c_int
    return lib,fn

def _native_direct(state,items,library):
    _,fn=_load_native(str(library));n=len(state.real)
    uu=np.ascontiguousarray([x[1] for x in items],dtype=np.uint64)
    vv=np.ascontiguousarray([x[2] for x in items],dtype=np.uint64)
    pp=np.ascontiguousarray([x[3] for x in items],dtype=np.int8)
    ss=np.ascontiguousarray([x[4] for x in items],dtype=np.int8)
    rr=np.ascontiguousarray(state.real,dtype=np.float64);ii=np.ascontiguousarray(state.imag,dtype=np.float64)
    out=np.empty(len(items),dtype=np.float64)
    if fn(n,len(items),*[a.ctypes.data for a in (rr,ii,uu,vv,pp,ss,out)]) or not np.isfinite(out).all():
        raise ArithmeticError("native Pauli correlation rejected")
    return out

def correlation_batch(state,paulis,*,force_direct=False,max_work=100_000_000,library=None):
    """Rigorous intervals for Pauli expectations of a dense affine state.

    For local shift u, form c[s]=conj(psi[s xor u])*psi[s] and transform
    with the Walsh character (-1)^(v dot s). Multiply by the exact canonical
    i^phase. The norm-error ledger covers the state, component products,
    and all bounded binary addition/reduction trees.
    """
    if state.refusal or state.sparse is not None:raise ValueError("dense admitted affine state required")
    if len(paulis)>1_000_000:raise ValueError("correlation count cap")
    locals={}
    for p in paulis:
        q,sign=state.program.observable(*p);locals[p]=(_local_pauli(q,state.rows,state.generators,state.basis),sign)
    groups={};out={}
    for p,(l,sign) in locals.items():
        if l is None:out[p]=ZERO
        else:groups.setdefault(l[0],[]).append((p,*l[1:],sign))
    n=len(state.real);rank=n.bit_length()-1;idx=np.arange(n,dtype=np.uint64)
    norm=_add(1.,state.error);norm2=_prod(norm,norm)
    numeric=_add(_prod(_gamma(4*n+16),norm2),_prod(128.*n,_ETA))
    radius=_add(_add(_prod(2.,state.error),_prod(state.error,state.error)),numeric)
    direct=transforms=work=0;native_items=[]
    forecast=sum(n*(len(items) if force_direct or len({v for _,v,phase,sign in items})<=rank+2 else rank+2)
                 for items in groups.values())
    if forecast>max_work:raise MemoryError("correlation budget")
    for u,items in groups.items():
        zcount=len({v for _,v,phase,sign in items})
        if force_direct or zcount<=rank+2:
            if library is not None:
                native_items.extend((p,u,v,phase,sign) for p,v,phase,sign in items)
                direct+=len(items);work+=n*len(items)
            else:
                for p,v,phase,sign in items:
                    d=state.expectation(*p,tolerance=2.)
                    out[p]=(d['lower'],d['upper']);direct+=1;work+=n
            continue
        # source-indexed correlation, no BLAS/reassociation.
        j=idx^np.uint64(u);r=state.real;i=state.imag
        ar=np.add(np.multiply(r[j],r),np.multiply(i[j],i))
        ai=np.subtract(np.multiply(r[j],i),np.multiply(i[j],r))
        wr,wi=_fwht(ar),_fwht(ai)
        transforms+=1;work+=n*(rank+2)
        for p,v,phase,sign in items:
            phase%=4
            x=sign*float(wr[v] if phase==0 else -wi[v] if phase==1 else -wr[v] if phase==2 else wi[v])
            lo,hi=max(-1.,_down(x-radius)),min(1.,_up(x+radius))
            if lo>hi:raise ArithmeticError("empty correlation interval")
            out[p]=(lo,hi)
    if native_items:
        vals=_native_direct(state,native_items,library)
        for (p,*_),x in zip(native_items,vals):
            lo,hi=max(-1.,_down(float(x)-radius)),min(1.,_up(float(x)+radius))
            if lo>hi:raise ArithmeticError("empty native correlation interval")
            out[p]=(lo,hi)
    return out,dict(walsh_transforms=transforms,direct_correlations=direct,native_correlations=len(native_items),correlation_work=work,unique_paulis=len(locals),state_error=state.error)

def execute(p,*,max_coefficients=4096,max_execute_work=10_000_000,tolerance=1e-8,force_direct=False,library=None):
    if not isinstance(p,CutPlan):raise ValueError("cut plan required")
    state=prepare_affine(p.prefix,basis=p.basis,max_coefficients=max_coefficients,sparse_fallback=False,max_work=max_execute_work)
    if state.refusal:return dict(admitted=False,reason=state.refusal,prefix_work=state.contributions)
    paulis=set(q for v in p.values for q in v)
    try:
        corr,stats=correlation_batch(state,paulis,force_direct=force_direct,max_work=max_execute_work-state.contributions,library=library)
    except MemoryError:
        return dict(admitted=False,reason="correlation budget",prefix_work=state.contributions)
    if state.contributions+stats["correlation_work"]>max_execute_work:return dict(admitted=False,reason="execution budget",prefix_work=state.contributions,**stats)
    out=[]
    for values in p.values:
        val=ZERO
        for q,c in values.items():val=_plus(val,_mul(c,corr[q]))
        lo,hi=max(-1.,val[0]),min(1.,val[1])
        if lo>hi:raise ArithmeticError("empty certified enclosure")
        width=_up(hi-lo) if hi!=lo else 0.
        out.append(dict(lower=lo,upper=hi,estimate=lo+(hi-lo)/2,diameter=width,admitted=width<=tolerance))
    return dict(admitted=all(x["admitted"] for x in out),results=out,cut=p.cut,prefix_rank=p.rank,
                prefix_coefficients=state.peak_coefficients,prefix_work=state.contributions,estimate=p.estimate,
                planning_work=p.planning_work,selected_tail_work=p.selected_tail_work,peak_tail_terms=p.peak_tail_terms,
                original_rotations=p.original_rotations,retained_rotations=p.retained_rotations,cone_checks=p.cone_checks,
                cuts_scored=p.cuts_scored,plan_stop=p.plan_stop,**stats)

def compile_expectations(program,observables,*,basis=0,tolerance=1e-8,max_coefficients=4096,
                         max_terms=4096,max_batch_terms=100000,max_plan_work=3_000_000,max_execute_work=10_000_000):
    p,err=plan(program,observables,basis=basis,max_coefficients=max_coefficients,max_terms=max_terms,
                 max_batch_terms=max_batch_terms,max_plan_work=max_plan_work,max_execute_work=max_execute_work)
    if p is None:return dict(admitted=False,**err)
    return execute(p,max_coefficients=max_coefficients,max_execute_work=max_execute_work,tolerance=tolerance)


def verify_plan(program,observables,p,*,max_work=10_000_000):
    """Replay selected cut from original compiled circuit; check exact interval maps.

    No cost-based choice, target values, or cached amplitudes used in this
    verifier. It checks the admitted certificate rather than predicting speed.
    """
    if not isinstance(p,CutPlan) or not isinstance(program,ContinuousProgram):
        return False
    try:
        mapped=[program.observable(x,z) for x,z in observables]
        rot,checks,_=_cone_union(program.rotations,[x for x,s in mapped],program.n)
        if not 0<=p.cut<=len(rot) or p.prefix!=_identity_program(program.n,rot[:p.cut]):return False
        spaces=_prefix_spaces(rot)
        if p.rank!=len(spaces[p.cut]) or p.retained_rotations!=len(rot):return False
        values=[_compress({q:ONE if s==1 else NEGONE},spaces[-1],p.basis) for q,s in mapped]
        work=0
        for i in range(len(rot)-1,p.cut-1,-1):
            nxt=[]
            for v in values:
                if work+2*len(v)>max_work:return False
                q,c=_step(v,*rot[i],spaces[i],p.basis);work+=c;nxt.append(q)
            values=nxt
        return tuple(values)==p.values and work==p.selected_tail_work
    except (ValueError,TypeError,ArithmeticError,AttributeError):return False


def _full_work(program,observables):
    _,g=_support(program);rank=len(g);size=1<<rank
    # Generous contraction bound; dedup and Walsh may only reduce this work.
    return rank,size*(2*len(program.rotations)+len(observables))

def _full_batch(program,observables,basis,max_coefficients,max_execute_work,tolerance,library=None):
    state=prepare_affine(program,basis=basis,max_coefficients=max_coefficients,sparse_fallback=False,max_work=max_execute_work)
    if state.refusal:return dict(admitted=False,reason=state.refusal,prefix_work=state.contributions)
    try:out,stats=correlation_batch(state,set(observables),max_work=max_execute_work-state.contributions,library=library)
    except MemoryError:return dict(admitted=False,reason="correlation budget",prefix_work=state.contributions)
    rows=[]
    for p in observables:
        lo,hi=out[p];width=_up(hi-lo) if lo!=hi else 0.
        rows.append(dict(lower=lo,upper=hi,estimate=lo+(hi-lo)/2,diameter=width,admitted=width<=tolerance))
    return dict(admitted=all(x["admitted"] for x in rows),results=rows,prefix_rank=len(state.generators),
                prefix_coefficients=state.peak_coefficients,prefix_work=state.contributions,**stats)

def unified_expectations(program,observables,*,basis=0,tolerance=1e-8,max_coefficients=4096,
                         max_terms=4096,max_batch_terms=100000,max_plan_work=3_000_000,max_execute_work=10_000_000,library=None):
    """Lazy structural portfolio; all attempted work/route refusals explicit."""
    from .continuous_heisenberg import expectation,_causal_rotations
    import time
    if not isinstance(program,ContinuousProgram) or not observables or len(observables)>4096:
        raise ValueError("compiled program and bounded observable batch required")
    if type(basis) is not int or not 0<=basis<1<<program.n:raise ValueError("basis")
    if any(type(x) is not int or x<1 for x in (max_coefficients,max_terms,max_batch_terms,max_plan_work,max_execute_work)):
        raise ValueError("positive resource caps")
    if not 0<=tolerance<=2:raise ValueError("tolerance")
    mapped=None
    attempts=[];t0=time.perf_counter();remaining=max_execute_work
    def mark(route,res,t):
        work=res.get("prefix_work",0)+res.get("correlation_work",0)+res.get("contributions",0)
        attempts.append(dict(route=route,admitted=res.get("admitted",False),seconds=time.perf_counter()-t,work=work,reason=res.get("reason")))
        return work
    def back():
        t=time.perf_counter();cap=max(1,remaining//len(observables))
        vals=[expectation(program,x,z,basis=basis,max_terms=max_terms,max_work=cap,tolerance=tolerance) for x,z in observables]
        r=dict(admitted=all(x["admitted"] for x in vals),results=vals,contributions=sum(x["contributions"] for x in vals))
        mark("heisenberg",r,t)
        return dict(r,selected_route="heisenberg",attempts=attempts,total_seconds=time.perf_counter()-t0)
    rank,work=_full_work(program,observables)
    # A finite backward branch upper bound, only used for few readouts to
    # avoid spending a large fraction of work on route selection itself.
    if len(observables)<=16:
        mapped=[program.observable(x,z) for x,z in observables]
        ub=0
        for p,s in mapped:
            cone,_=_causal_rotations(program.rotations,p,program.n)
            c=len(cone);ub+=1<<(min(c+1,60))
        if ub<work and ub<=remaining:return back()
    if (1<<rank)<=max_coefficients and work<=remaining:
        t=time.perf_counter();r=_full_batch(program,observables,basis,max_coefficients,remaining,tolerance,library)
        remaining-=mark("affine_shared",r,t)
        if r["admitted"]:return dict(r,selected_route="affine_shared",attempts=attempts,total_seconds=time.perf_counter()-t0)
    # A union of each exact observable cone preserves all requested operator
    # readouts, not the whole state. Retain the original final tableau.
    if mapped is None:mapped=[program.observable(x,z) for x,z in observables]
    rot,checks,fb=_cone_union(program.rotations,[x for x,s in mapped],program.n)
    if len(rot)<len(program.rotations):
        reduced=ContinuousProgram(program.n,rot,program.ximages,program.zimages,program.cliffords,program.original_rotations)
        rank,work=_full_work(reduced,observables)
        if (1<<rank)<=max_coefficients and work<=remaining:
            t=time.perf_counter();r=_full_batch(reduced,observables,basis,max_coefficients,remaining,tolerance,library)
            remaining-=mark("cone_affine_shared",r,t)
            if r["admitted"]:return dict(r,selected_route="cone_affine_shared",attempts=attempts,cone_checks=checks,
                                          retained_rotations=len(rot),total_seconds=time.perf_counter()-t0)
    # Certified factor route: discover tensor factors in hidden affine
    # coordinates, permit bounded coherent Pauli cuts. Preflight *whole batch*
    # against worst-case overlap work rather than treating queries as free.
    if remaining>0:
        from .r37_external_factored import discover_factor_plan,prepare_factored_affine,verify_factor_plan
        t=time.perf_counter()
        fp=discover_factor_plan(program,basis,max_factor_rank=min(12,max_coefficients.bit_length()-1),
                 max_branches=64,max_slots=min(1<<18,max_coefficients*16),max_work=remaining) if max_coefficients>=2 else None
        if fp is not None:
            B=1<<fp.cuts
            upper=fp.slots*(B+1)//2*len(observables)
            if upper<remaining and verify_factor_plan(program,fp,basis):
                f=prepare_factored_affine(program,basis=basis,max_factor_rank=min(12,max_coefficients.bit_length()-1),
                       max_branches=64,max_slots=min(1<<18,max_coefficients*16),max_work=remaining)
                if not f.refusal and f.work+upper<=remaining:
                    vals=[f.expectation(x,z,tolerance=tolerance) for x,z in observables]
                    r=dict(admitted=all(x["admitted"] for x in vals),results=vals,contributions=f.work+sum(x.get("overlap_work",0) for x in vals),
                           factor_ranks=[len(g) for g in fp.groups],coherent_cuts=fp.cuts,stored_amplitudes=fp.slots,certificate_replay=True)
                    remaining-=mark("factored_affine",r,t)
                    if r["admitted"]:return dict(r,selected_route="factored_affine",attempts=attempts,total_seconds=time.perf_counter()-t0)
                else: remaining-=mark("factored_affine",dict(admitted=False,reason="batch bound or state refusal",contributions=f.work),t)
            else:mark("factored_affine",dict(admitted=False,reason="batch overlap bound or certificate"),t)
        else:mark("factored_affine",dict(admitted=False,reason="factor structure or budget"),t)
    if remaining>0:
        t=time.perf_counter();p,err=plan(program,observables,basis=basis,max_coefficients=max_coefficients,max_terms=max_terms,
                    max_batch_terms=max_batch_terms,max_plan_work=max_plan_work,max_execute_work=remaining)
        if p is not None:
            v=verify_plan(program,observables,p,max_work=max_plan_work)
            if not v:raise ArithmeticError("bidirectional certificate rejected")
            r=execute(p,max_coefficients=max_coefficients,max_execute_work=remaining,tolerance=tolerance,library=library)
            r["certificate_replay"]=True;remaining-=mark("bidirectional",r,t)
            if r["admitted"]:return dict(r,selected_route="bidirectional",attempts=attempts,total_seconds=time.perf_counter()-t0)
        else:mark("bidirectional",dict(admitted=False,**err),t)
    if remaining<len(observables):return dict(admitted=False,selected_route="refused",reason="total execution budget",attempts=attempts,total_seconds=time.perf_counter()-t0)
    return back()
