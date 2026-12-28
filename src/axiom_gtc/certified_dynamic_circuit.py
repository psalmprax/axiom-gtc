"""Bounded dynamic qubit observable compiler and certified branch replay.

Computational measurements, resets and classical single-bit feed-forward
are genuine nonunitary steps; unnormalized classical-history branches
remain distinct. Exact structural output cone includes classical liveness.
Numerical state error is bounded on the direct sum of branch amplitudes.
This is not a hardware dynamic-circuit optimizer or fault-tolerance proof.
"""
from dataclasses import dataclass
import math
import numpy as np
from .continuous_heisenberg import PhaseAngle,certified_trig,_up,_down
from .certified_affine_state import (_norm_roundoff,_mid_radius,_half,_parity,_rotate_components,_gamma,_add,_prod,_ETA)

_ARITY={"H":1,"S":1,"SDG":1,"X":1,"Y":1,"Z":1,"CX":2,"CNOT":2,"CZ":2,"SWAP":2}

def _angle(a):return a if isinstance(a,PhaseAngle) else PhaseAngle.radians(a)

def _unitary(n,row):
    if not isinstance(row,(tuple,list)) or not row:raise ValueError("invalid row")
    op,*w=row
    if op in _ARITY:
        if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
            raise ValueError("Clifford wires")
        return (op,*w),sum(1<<q for q in w)
    if op in ("RX","RY","RZ","T","TDG"):
        if len(w)!=(1 if op in ("T","TDG") else 2) or type(w[0]) is not int or not 0<=w[0]<n:
            raise ValueError("rotation wires")
        x=(1<<w[0]) if op in ("RX","RY") else 0
        z=(1<<w[0]) if op in ("RY","RZ","T","TDG") else 0
        t=PhaseAngle.pi(1 if op=="T" else -1,4) if op in ("T","TDG") else _angle(w[1])
        return ("R",x,z,t),x|z
    if op=="R" and len(w)==3:
        x,z,a=w
        if any(type(q) is not int or not 0<=q<1<<n for q in (x,z)):raise ValueError("Pauli masks")
        return ("R",x,z,_angle(a)),x|z
    raise ValueError("unsupported dynamic unitary")

def _validate(n,clbits,program):
    if type(n) is not int or not 1<=n<=20 or type(clbits) is not int or not 1<=clbits<=64:
        raise ValueError("dynamic width")
    out=[]
    for i,row in enumerate(program):
        if i>=100_000 or not isinstance(row,(tuple,list)) or not row:raise ValueError("program bound")
        op,*w=row
        if op=="M":
            if len(w)!=2 or type(w[0]) is not int or not 0<=w[0]<n or type(w[1]) is not int or not 0<=w[1]<clbits:
                raise ValueError("measurement wires")
            out.append((op,*w))
        elif op=="RESET":
            if len(w)!=1 or type(w[0]) is not int or not 0<=w[0]<n:raise ValueError("reset")
            out.append((op,*w))
        elif op in ("IF","IF_MASK"):
            if len(w)!=3 or type(w[0]) is not int or type(w[1]) is not int:
                raise ValueError("conditional wires")
            if op=="IF":
                if not 0<=w[0]<clbits or w[1] not in (0,1):raise ValueError("conditional bit")
            else:
                if not 0<w[0]<1<<clbits or w[1]<0 or w[1]&~w[0]:raise ValueError("conditional bitmask")
            u,_=_unitary(n,w[2]);out.append((op,w[0],w[1],u))
        else:
            u,_=_unitary(n,row);out.append(u)
    return tuple(out)

def dynamic_observable_cone(n,clbits,program,observables,*,classical_mask=0):
    """Exact channel light cone for quantum and classical output moments."""
    ops=_validate(n,clbits,program)
    if type(classical_mask) is not int or not 0<=classical_mask<1<<clbits:raise ValueError("classical mask")
    active=0;live=classical_mask;keep=[]
    for x,z in observables:
        if any(type(v) is not int or not 0<=v<1<<n for v in (x,z)):raise ValueError("observable")
        active|=x|z
    for op,*w in reversed(ops):
        if op=="M":
            q,c=w
            if (active>>q&1) or (live>>c&1):
                keep.append((op,*w))
                if live>>c&1:active|=1<<q
                live&=~(1<<c)
        elif op=="RESET":
            q=w[0]
            if active>>q&1:
                keep.append((op,*w));active&=~(1<<q)
        elif op in ("IF","IF_MASK"):
            c,v,row=w;_,support=_unitary(n,row)
            if active&support:
                keep.append((op,*w));active|=support;live|=(1<<c if op=="IF" else c)
        else:
            _,support=_unitary(n,(op,*w))
            if active&support:
                keep.append((op,*w));active|=support
    return {"program":tuple(reversed(keep)),"removed":len(ops)-len(keep),
            "input_quantum_support":active,"input_classical_support":live}


@dataclass
class DynamicResult:
    n:int
    clbits:int
    branches:list
    error:float
    peak_coefficients:int
    steps:int
    refusal:str|None=None
    def _value(self,x,z,classical_mask,probability_value=None,tolerance=1e-8):
        if not isinstance(tolerance,(float,int)) or not math.isfinite(tolerance) or not 0<=tolerance<=2:
            raise ValueError("tolerance")
        if any(type(v) is not int or not 0<=v<1<<self.n for v in (x,z)):
            raise ValueError("observable mask")
        if type(classical_mask) is not int or not 0<=classical_mask<1<<self.clbits:raise ValueError("classical mask")
        if probability_value is not None and (type(probability_value) is not int or probability_value&~classical_mask):
            raise ValueError("probability pattern")
        low=0. if probability_value is not None else -1.
        if self.refusal:return {"lower":low,"upper":1.,"diameter":1.-low,"admitted":False,"reason":self.refusal}
        m=1<<self.n;idx=np.arange(m,dtype=np.uint64);src=idx^np.uint64(x)
        sg=1-2*_parity(src,z);phase=(x&z).bit_count()&3
        total=0.;count=0
        for bits,r,i in self.branches:
            if probability_value is not None and bits&classical_mask!=probability_value:continue
            a,b=_rotate_components(r[src],i[src],phase,sg)
            val=float(np.sum(r*a+i*b,dtype=np.float64))
            if probability_value is None and (bits&classical_mask).bit_count()&1:val=-val
            total+=val;count+=m
        norm=_add(1.,self.error)
        numeric=_add(_prod(_gamma(2*count+len(self.branches)+4),_prod(norm,norm)),_prod(64.*max(1,count),_ETA))
        rad=_add(_add(_prod(2.,self.error),_prod(self.error,self.error)),numeric)
        a,b=max(low,_down(total-rad)),min(1.,_up(total+rad))
        if a>b:raise ArithmeticError("dynamic enclosure")
        width=_up(b-a) if a!=b else 0.
        return {"lower":a,"upper":b,"estimate":a+(b-a)/2,"diameter":width,"admitted":width<=tolerance,
                "state_error":self.error,"numeric_error":numeric}
    def expectation(self,x,z=0,*,classical_mask=0,tolerance=1e-8):
        return self._value(x,z,classical_mask,tolerance=tolerance)
    def probability(self,mask,value,*,tolerance=1e-8):
        return self._value(0,0,mask,value,tolerance)


def replay_dynamic(n,clbits,program,*,basis=0,max_coefficients=16384,max_work=10_000_000):
    ops=_validate(n,clbits,program)
    if type(basis) is not int or not 0<=basis<1<<n or type(max_coefficients) is not int or not 1<=max_coefficients<=1<<20:
        raise ValueError("dynamic budget")
    if type(max_work) is not int or not 1<=max_work<=100_000_000:raise ValueError("work budget")
    m=1<<n
    if m>max_coefficients:return DynamicResult(n,clbits,[],0.,0,0,"state cap")
    idx=np.arange(m,dtype=np.uint64);r=np.zeros(m);i=np.zeros(m);r[basis]=1.
    branches=[(0,r,i)];err=0.;peak=m;work=0
    def unitary(row,condition=None):
        nonlocal branches,err
        op,*w=row
        selected=lambda bits:condition is None or bits&condition[0]==condition[1]
        active=sum(selected(b) for b,_,_ in branches)
        if not active:return
        out=[]
        if op=="R":
            x,z,a=w;src=idx^np.uint64(x);sg=1-2*_parity(src,z)
            c,dc=_mid_radius(certified_trig(_half(a))[0]);s,ds=_mid_radius(certified_trig(_half(a))[1])
            for bits,r,i in branches:
                if selected(bits):
                    ar,ai=_rotate_components(r[src],i[src],(x&z).bit_count()-1,sg)
                    r=np.add(c*r,s*ar);i=np.add(c*i,s*ai)
                out.append((bits,r,i))
            err=_norm_roundoff(err,c,s,dc,ds,m*active)
        elif op=="H":
            bit=np.uint64(1<<w[0]);src=idx^bit;sg=1-2*((idx&bit)!=0).astype(np.int8)
            c,dc=_mid_radius(certified_trig(PhaseAngle.pi(1,4))[0])
            for bits,r,i in branches:
                if selected(bits):r=c*r[src]+c*sg*r;i=c*i[src]+c*sg*i
                out.append((bits,r,i))
            err=_norm_roundoff(err,c,c,dc,dc,m*active)
        else:
            for bits,r,i in branches:
                if not selected(bits):
                    out.append((bits,r,i));continue
                q=w[0];bit=np.uint64(1<<q)
                if op in ("X","Y","Z"):
                    x=(1<<q) if op!="Z" else 0;z=(1<<q) if op!="X" else 0
                    src=idx^np.uint64(x);sg=1-2*_parity(src,z)
                    r,i=_rotate_components(r[src],i[src],(x&z).bit_count(),sg)
                elif op in ("S","SDG"):
                    choose=(idx&bit)!=0
                    r,i=np.where(choose,-i if op=="S" else i,r),np.where(choose,r if op=="S" else -r,i)
                elif op in ("CX","CNOT"):
                    src=idx^(((idx>>np.uint64(q))&1)*np.uint64(1<<w[1]));r,i=r[src],i[src]
                elif op=="CZ":
                    sg=1-2*(((idx&bit)!=0)&((idx&np.uint64(1<<w[1]))!=0)).astype(np.int8);r,i=sg*r,sg*i
                elif op=="SWAP":
                    target=w[1];flag=((idx>>np.uint64(q))^(idx>>np.uint64(target)))&1
                    src=idx^(flag*np.uint64((1<<q)|(1<<target)));r,i=r[src],i[src]
                else:raise ValueError(op)
                out.append((bits,r,i))
        branches=out
    for step,(op,*w) in enumerate(ops):
        if work+2*m*len(branches)>max_work:return DynamicResult(n,clbits,branches,err,peak,step,"work cap")
        work+=2*m*len(branches)
        if op in ("M","RESET"):
            q=w[0]
            if 2*m*len(branches)>max_coefficients:
                return DynamicResult(n,clbits,branches,err,peak,step,"branch cap")
            mask=(idx&np.uint64(1<<q))!=0
            src=idx^np.uint64(1<<q);out=[]
            for bits,r,i in branches:
                for value in (0,1):
                    select=mask if value else ~mask
                    rr=np.where(select,r,0.);ii=np.where(select,i,0.)
                    if not np.any(rr) and not np.any(ii):continue
                    bb=bits
                    if op=="M":bb=(bits&~(1<<w[1]))|(value<<w[1])
                    if op=="RESET" and value:rr,ii=rr[src],ii[src]
                    out.append((bb,rr,ii))
            branches=out;peak=max(peak,m*len(branches))
        elif op=="IF":unitary(w[2],condition=(1<<w[0],w[1]<<w[0]))
        elif op=="IF_MASK":unitary(w[2],condition=(w[0],w[1]))
        else:unitary((op,*w))
        if err>=.5:return DynamicResult(n,clbits,branches,err,peak,step+1,"error budget")
    return DynamicResult(n,clbits,branches,err,peak,len(ops))
