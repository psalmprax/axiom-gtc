"""Coherent native Pauli history contraction, with verified affine coordinates.

Noncanonical Pauli basis X^x Z^z allows all Clifford bit transport to remain
affine. Non-Clifford rotations add one Boolean choice, with exact complex
phase. Terminal X=0 is an affine constraint. A bounded separator contraction
sums *all* legal histories, not sampled/truncated trajectories.
"""
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from operator import xor
from hashlib import sha256
import json
import math
import numpy as np
from .continuous_heisenberg import PhaseAngle, certified_trig, _angle
from .exact_separator_tensor import _build_plan, SeparatorLimit

_U = 2.0**-53
_ETA = np.nextafter(0.0, 1.0)
_ARITY = {"H":1,"S":1,"SDG":1,"X":1,"Y":1,"Z":1,"CX":2,"CNOT":2,"CZ":2,"SWAP":2}

def _bits(m):
    while m:
        v=m&-m;m^=v;yield v.bit_length()-1

def _xor(xs):
    return reduce(xor,xs,0)

def _trace(n,gates,observable,basis):
    # Bit 0 is an affine constant, bits 1..m are history choices.
    x,z=([int(a>>j&1) for j in range(n)] for a in observable)
    factors=[("iphase",(),(observable[0]&observable[1]).bit_count()%4)]
    m=0
    for g in reversed(gates):
        if not isinstance(g,(tuple,list)) or not g:raise ValueError("gate row")
        op,*w=g
        if op in _ARITY:
            if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
                raise ValueError("Clifford wire")
            a=w[0]
            if op=="H":
                factors.append(("minus-product",(x[a],z[a]),None));x[a],z[a]=z[a],x[a]
            elif op in ("S","SDG"):
                # S† X S = -i XZ; SDG† X SDG = i XZ.
                factors.append(("iphase-bit",(x[a],),3 if op=="S" else 1));z[a]^=x[a]
            elif op in ("X","Y","Z"):
                factors.append(("iphase-bit",((z[a] if op=="X" else x[a] if op=="Z" else x[a]^z[a]),),2))
            else:
                b=w[1]
                if op in ("CX","CNOT"):x[b]^=x[a];z[a]^=z[b]
                elif op=="CZ":
                    factors.append(("minus-product",(x[a],x[b]),None));z[a]^=x[b];z[b]^=x[a]
                else:x[a],x[b]=x[b],x[a];z[a],z[b]=z[b],z[a]
            continue
        if op in ("RX","RY","RZ","T","TDG"):
            if len(w)!=(1 if op in ("T","TDG") else 2) or type(w[0]) is not int or not 0<=w[0]<n:
                raise ValueError("rotation wire")
            a=w[0]
            px=(1<<a) if op in ("RX","RY") else 0
            pz=(1<<a) if op in ("RY","RZ","T","TDG") else 0
            angle=PhaseAngle.pi(1 if op=="T" else -1,4) if op in ("T","TDG") else _angle(w[1])
        elif op=="R" and len(w)==3:
            px,pz,angle=w;angle=_angle(angle)
            if any(type(q) is not int or not 0<=q<1<<n for q in (px,pz)):raise ValueError("rotation mask")
        else:raise ValueError("unsupported operation")
        if not (px or pz) or (not angle.r and not angle.p):continue
        anti=_xor(chain((z[j] for j in _bits(px)),(x[j] for j in _bits(pz))))
        if anti==0:continue
        m+=1;h=1<<m
        # U† Q U = Q if commute, else cos θ Q + i sin θ P Q.
        # P Q incurs the exact sign (-1)^(p_z dot current_x).
        sign=_xor(x[j] for j in _bits(pz))
        factors.append(("rotation",(h,anti,sign),(angle,(1+(px&pz).bit_count())%4)))
        for j in _bits(px):x[j]^=h
        for j in _bits(pz):z[j]^=h
    rows=tuple(v for v in x if v)
    factors.append(("iphase-bit",(_xor(z[j] for j in _bits(basis)),),2))
    return m,tuple(factors),rows

def _substitute(lit,repl):
    return (lit&1)^_xor(repl[i] for i in _bits(lit&~1))

def _chart(m,rows,high=True):
    """Terminal affine solution, with independently checked rank and image."""
    piv={};witness={}
    for j,v in enumerate(rows):
        combination=1<<j
        while v&~1:
            mask=v&~1
            q=mask.bit_length()-1 if high else (mask&-mask).bit_length()-1
            if q not in piv:piv[q]=v;witness[q]=combination;break
            v^=piv[q];combination^=witness[q]
        if v==1:
            if _xor(rows[i] for i in _bits(combination))!=1:raise AssertionError("contradiction certificate")
            return None
    free=tuple(i for i in range(1,m+1) if i not in piv)
    r={j:1<<(k+1) for k,j in enumerate(free)}
    for q in sorted(piv,reverse=not high):
        r[q]=_substitute(piv[q]^(1<<q),r)
    if not verify_chart(m,rows,r,free):raise AssertionError("affine terminal certificate")
    return r,free

def verify_chart(m,rows,repl,free):
    if set(repl)!=set(range(1,m+1)) or len(set(free))!=len(free):return False
    if any(type(v) is not int or not 0<=v<1<<(len(free)+1) for v in repl.values()):return False
    if any(repl[j]!=1<<(i+1) for i,j in enumerate(free)):return False
    if any(_substitute(v,repl)!=0 for v in rows):return False
    # Ascending pivot verifier independent of construction ordering.
    rank={}
    for v in rows:
        v>>=1
        while v:
            q=v&-v
            if q not in rank:rank[q]=v;break
            v^=rank[q]
    return len(rank)+len(free)==m

@dataclass(frozen=True)
class Graph:
    scopes:tuple
    tables:tuple
    branches:int
    free:int
    auxiliaries:int
    chart:str

def _midrad(bounds):
    lo,hi=bounds
    if lo==hi:return lo,0.
    m=(lo+hi)*.5
    return m,math.nextafter(max(abs(m-lo),abs(hi-m)),math.inf)

def _graph(m,original,rows,chart,max_width):
    if chart!="local":
        sol=_chart(m,rows,high=chart=="terminal-high")
        if sol is None:return None
        repl,free=sol
        specs=[(k,tuple(_substitute(l,repl) for l in lits),p) for k,lits,p in original]
        count=len(free)
    else:
        count=m;specs=list(original)+[("zero",(v,),None) for v in rows]
    start=count;scopes=[];tables=[];cached={}
    def append(scope,r,i,e):
        scopes.append(tuple(scope));tables.append((np.asarray(r,dtype=np.float64).reshape((2,)*len(scope)),
            np.asarray(i,dtype=np.float64).reshape((2,)*len(scope)),np.asarray(e,dtype=np.float64).reshape((2,)*len(scope))))
    def materialize(lit):
        nonlocal count
        mask=lit&~1;b=lit&1
        if mask.bit_count()<=1:return lit
        if mask not in cached:
            # Divide into balanced halves; common affine parities are reused.
            ids=list(_bits(mask));k=len(ids)//2
            a=materialize(_xor(1<<j for j in ids[:k]));d=materialize(_xor(1<<j for j in ids[k:]))
            count+=1;q=1<<count
            scope=tuple(sorted((_bits(a|d|q))));N=1<<len(scope)
            vals=np.array([int((i.bit_count()&1)==0) for i in range(N)],float)
            append(scope,vals,np.zeros(N),np.zeros(N));cached[mask]=q
        return cached[mask]^b
    touched=set()
    for k,lits,p in specs:
        mask=0
        for l in lits:mask|=l&~1
        if mask.bit_count()>max_width:
            lits=tuple(materialize(l) for l in lits)
            mask=0
            for l in lits:mask|=l&~1
        scope=tuple(_bits(mask));N=1<<len(scope);touched.update(scope)
        pos={q:len(scope)-1-i for i,q in enumerate(scope)}
        args=[]
        for l in lits:
            mask2=sum(1<<pos[q] for q in _bits(l&~1))
            args.append(np.array([((i&mask2).bit_count()&1)^(l&1) for i in range(N)],dtype=np.uint8))
        r=np.zeros(N);i=np.zeros(N);e=np.zeros(N)
        if k=="iphase":v=(1j)**p;r[:]=v.real;i[:]=v.imag
        elif k=="iphase-bit":
            v=np.where(args[0],(1j)**p,1.);r[:]=v.real;i[:]=v.imag
        elif k=="minus-product":r[:]=1.-2.*(args[0]&args[1])
        elif k=="zero":r[:]=1.-args[0]
        elif k=="rotation":
            h,anti,sign=args;angle,phase=p
            C,S=certified_trig(angle);c,ce=_midrad(C);s,se=_midrad(S)
            stay=h==0;branch=(h!=0)&(anti!=0)
            r[stay]=np.where(anti[stay],c,1.);e[stay]=np.where(anti[stay],ce,0.)
            v=(1j)**phase;r[branch]=v.real*s*(1.-2.*sign[branch]);i[branch]=v.imag*s*(1.-2.*sign[branch]);e[branch]=se
        else:raise AssertionError(k)
        append(scope,r,i,e)
    # A history variable eliminated from every factor remains a free sum.
    seen=set(chain.from_iterable(scopes))
    for j in range(1,count+1):
        if j not in seen:append((j,),[1.,1.],[0.,0.],[0.,0.])
    return Graph(tuple(scopes),tuple(tables),m,start,count-start,chart)

def _up(a):
    return np.nextafter(a,np.inf)
def _add(a,b):
    return _up(a+b)
def _mul(a,b):
    return _up(a*b)
def _norm(r,i):
    return _add(abs(r),abs(i))

def _prod(a,b):
    ar,ai,ae=a;br,bi,be=b
    # Exact signed monomial factors: no roundoff in permutation/negation.
    if not np.any(be) and np.all(abs(br)+abs(bi)<=1) and np.all((br==0)|(abs(br)==1)) and np.all((bi==0)|(abs(bi)==1)):
        return ar*br-ai*bi,ar*bi+ai*br,ae*(abs(br)+abs(bi))
    if not np.any(ae) and np.all(abs(ar)+abs(ai)<=1) and np.all((ar==0)|(abs(ar)==1)) and np.all((ai==0)|(abs(ai)==1)):
        return _prod(b,a)
    r=ar*br-ai*bi;i=ar*bi+ai*br
    A,B=_norm(ar,ai),_norm(br,bi)
    e=_add(_add(_mul(A,be),_mul(B,ae)),_mul(ae,be))
    # L1 complex product error: two binary multiplications and one addition
    # per component. Conservative gamma_8 (strictly > standard gamma_3).
    e=_add(e,_add(_mul(16*_U,_mul(A,B)),128*_ETA))
    return r,i,e

def _sum2(a,axis):
    r,i,e=a
    x=[np.take(q,0,axis=axis) for q in a];y=[np.take(q,1,axis=axis) for q in a]
    R=x[0]+y[0];I=x[1]+y[1]
    E=_add(_add(x[2],y[2]),_add(_mul(4*_U,_add(_norm(x[0],x[1]),_norm(y[0],y[1]))),8*_ETA))
    return R,I,E

def _verify_plan(scopes,plan):
    # Reconstruct each elimination bucket independently, ensuring no factor
    # disappears or variable is left behind.
    active={i:set(s) for i,s in enumerate(scopes)}
    for q,ids,output,union,out,_ in plan.operations:
        expected={j for j,s in active.items() if q in s}
        if set(ids)!=expected or not expected:return False
        joined=set().union(*(active[j] for j in ids))
        if set(union)!=joined or set(out)!=joined-{q}:return False
        for j in ids:del active[j]
        if output in active:return False
        active[output]=set(out)
    return set(active)==set(plan.residual) and not any(active.values())

def _contract(graph,plan):
    if not _verify_plan(graph.scopes,plan):raise AssertionError("separator certificate")
    active={i:(sc,tab) for i,(sc,tab) in enumerate(zip(graph.scopes,graph.tables))}
    with np.errstate(over="raise",invalid="raise"):
        for q,ids,output,union,out,_ in plan.operations:
            product=None
            for j in ids:
                sc,v=active.pop(j);shape=tuple(2 if x in sc else 1 for x in union)
                v=tuple(a.reshape(shape) for a in v)
                product=v if product is None else _prod(product,v)
            # Broadcast only when a variable does not occur in a numeric array.
            product=tuple(np.broadcast_to(a,(2,)*len(union)) for a in product)
            active[output]=(out,_sum2(product,union.index(q)))
        result=(np.asarray(1.),np.asarray(0.),np.asarray(0.))
        for j in plan.residual:result=_prod(result,active[j][1])
    return tuple(float(a) for a in result)

def expectation_flow(n,gates,observable,*,basis=0,max_table_entries=1<<16,
                     max_live_entries=1<<19,max_work=12_000_000,tolerance=1e-8):
    """Return certified observable enclosure or explicit resource refusal."""
    if type(n) is not int or not 1<=n<=256 or type(basis) is not int or not 0<=basis<1<<n:
        raise ValueError("width or basis")
    if len(observable)!=2 or any(type(x) is not int or not 0<=x<1<<n for x in observable):
        raise ValueError("observable")
    if not (0<tolerance<=1 and 2<=max_table_entries<=1<<20 and max_table_entries<=max_live_entries<=1<<22 and 1<=max_work<=100_000_000):
        raise ValueError("resource limits")
    gates=tuple(gates)
    if len(gates)>20_000:raise ValueError("gate cap")
    m,trace,rows=_trace(n,gates,observable,basis)
    if m>1024:return dict(admitted=False,reason="history cap",branches=m)
    candidates=[];fail=[]
    # Static structural selection, no answer or external comparison used.
    for chart in ("terminal-high","terminal-low","local"):
        for width in (4,7):
            try:
                g=_graph(m,trace,rows,chart,width)
                if g is None:return dict(admitted=True,estimate=0.,lower=0.,upper=0.,branches=m,
                    free=0,auxiliaries=0,chart="inconsistent terminal",peak_live_entries=0,peak_table_entries=0,estimated_ring_products=0)
                p=_build_plan(g.scopes,max_table_entries,max_live_entries,max_work)
                metric=p.metrics
                candidates.append((metric["estimated_ring_products"],metric["peak_live_entries"],chart,width,g,p))
                if metric["peak_separator_width"]<=3:break
            except SeparatorLimit as exc:fail.append(str(exc))
        if candidates and candidates[-1][5].metrics["peak_separator_width"]<=3:break
    if not candidates:return dict(admitted=False,reason="separator cap",branches=m,detail=sorted(set(fail)))
    _,_,chart,width,g,p=min(candidates,key=lambda x:x[:4])
    metrics={**p.metrics,"branches":m,"free":g.free,"auxiliaries":g.auxiliaries,"chart":chart,"local_width":width,
             "candidate_plans":len(candidates),"certificate":p.certificate["sha256"]}
    try:r,i,e=_contract(g,p)
    except (FloatingPointError,OverflowError):return dict(admitted=False,reason="arithmetic overflow",**metrics)
    lo=max(-1.,math.nextafter(r-e,-math.inf));hi=min(1.,math.nextafter(r+e,math.inf))
    if not all(map(math.isfinite,(r,i,e))) or abs(i)>e or lo>hi or hi-lo>2*tolerance:
        return dict(admitted=False,reason="certified numeric width",estimate=r,imaginary=i,error_bound=e,**metrics)
    return dict(admitted=True,estimate=(lo+hi)*.5,lower=lo,upper=hi,imaginary=i,error_bound=e,**metrics)
