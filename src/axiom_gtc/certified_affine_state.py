"""Certified continuous quantum state on its reachable affine X chart.

Exact GF(2) support compression, unitary Pauli propagation with a global
binary64 norm-error ledger, and bounded sparse truncation. No arbitrary
64-qubit full-state advantage. The existing Heisenberg engine is a
complementary route; no previous default is changed.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math
import numpy as np
from .continuous_heisenberg import ContinuousProgram,PhaseAngle,certified_trig,_up,_down,_sadd,_sqrt_upper

_U=F(1,2**53)
_ETA=math.ldexp(1.,-1074) # conservative absolute error floor (one minsub)

def _upper_fraction(x):
    y=float(x)
    return _up(y) if F.from_float(y)<x else y

def _gamma(k):
    if k*_U>=1:raise ArithmeticError("roundoff budget")
    return _upper_fraction(k*_U/(1-k*_U))

def _prod(a,b):
    if not a or not b:return 0.
    return _up(a*b)

def _add(a,b):return _sadd(a,b)

def _norm_roundoff(error,c,s,dc,ds,m):
    # For each real component, two RNE products then one RNE addition.
    # Triangle underflow ledger is deliberately much larger than the
    # sqrt(2*m)-scaled local bound; assumes gradual underflow, no overflow.
    cap=_add(1.,error)
    coeff=_add(_add(dc,ds),_prod(_gamma(2),_add(abs(c),abs(s))))
    return _add(error,_add(_prod(coeff,cap),_prod(16.*m,_ETA)))

def _mid_radius(i):
    m=i[0]/2+i[1]/2
    delta=max(abs(m-i[0]),abs(m-i[1]))
    return m,(_up(delta) if delta else 0.)

def _half(a):
    return PhaseAngle(a.r/2,a.p/2)

def _coordinates(x,rows):
    tag=0
    while x:
        k=x.bit_length()-1
        if k not in rows:return None
        row,j=rows[k]
        x^=row;tag^=1<<j
    return tag

def _support(program):
    rows={};generators=[]
    for (x,z),a in program.rotations:
        v=x
        while v:
            k=v.bit_length()-1
            if k not in rows:
                rows[k]=(v,len(generators));generators.append(v);break
            v^=rows[k][0]
    return rows,tuple(generators)

def _local_pauli(p,rows,generators,basis):
    x,z=p
    u=_coordinates(x,rows)
    if u is None:return None
    v=sum(((g&z).bit_count()&1)<<j for j,g in enumerate(generators))
    # Keep physical canonical phase explicitly; basis offset gives sign.
    phase=((x&z).bit_count()+2*((basis&z).bit_count()&1))&3
    return u,v,phase

def _parity(indices,mask):
    v=indices&np.uint64(mask)
    for k in (32,16,8,4,2,1):v^=v>>np.uint64(k)
    return (v&1).astype(np.int8)

def _rotate_components(r,i,phase,sign):
    phase&=3
    if phase==0:return sign*r,sign*i
    if phase==1:return -sign*i,sign*r
    if phase==2:return -sign*r,-sign*i
    return sign*i,-sign*r

def _scalar_phase(r,i,phase,sign):
    phase&=3
    if phase==0:return sign*r,sign*i
    if phase==1:return -sign*i,sign*r
    if phase==2:return -sign*r,-sign*i
    return sign*i,-sign*r

@dataclass
class AffineState:
    program:ContinuousProgram
    rows:dict
    generators:tuple
    basis:int
    real:object
    imag:object
    sparse:object
    error:float
    route:str
    peak_coefficients:int
    contributions:int
    discarded:int
    refusal:str|None=None

    def expectation(self,x,z=0,*,tolerance=1e-8):
        if not isinstance(tolerance,(int,float)) or not math.isfinite(tolerance) or not 0<=tolerance<=2:
            raise ValueError("tolerance")
        p,sign=self.program.observable(x,z)
        local=_local_pauli(p,self.rows,self.generators,self.basis)
        if local is None:
            return {"lower":0.,"upper":0.,"estimate":0.,"diameter":0.,"admitted":True,
                    "route":self.route,"exact_support_zero":True,"state_error":self.error}
        if self.refusal:
            return {"lower":-1.,"upper":1.,"estimate":0.,"diameter":2.,"admitted":False,
                    "route":self.route,"reason":self.refusal,"state_error":self.error}
        u,v,phase=local
        if self.sparse is None:
            n=len(self.real);idx=np.arange(n,dtype=np.uint64);source=idx^np.uint64(u)
            sg=1-2*_parity(source,v)
            a,b=_rotate_components(self.real[source],self.imag[source],phase,sg)
            # Two explicit products, explicit binary reduction; worst-case
            # summation bound covers any binary reduction tree of the terms.
            total=float(np.sum(self.real*a+self.imag*b,dtype=np.float64))
        else:
            n=len(self.sparse);total=0.
            for j,(r,i) in self.sparse.items():
                k=j^u;src=self.sparse.get(k)
                if src is None:continue
                a,b=_scalar_phase(*src,phase,-1 if (k&v).bit_count()&1 else 1)
                total+=r*a+i*b
        norm=_add(1.,self.error)
        norm2=_prod(norm,norm)
        numeric=_add(_prod(_gamma(2*n+4),norm2),_prod(32.*n,_ETA))
        # ||P||=1, normalized true state and error in l2.
        radius=_add(_add(_prod(2.,self.error),_prod(self.error,self.error)),numeric)
        total*=sign
        lo=max(-1.,_down(total-radius));hi=min(1.,_up(total+radius))
        if lo>hi:raise ArithmeticError("empty physical observable enclosure")
        width=_up(hi-lo) if lo!=hi else 0.
        return {"lower":lo,"upper":hi,"estimate":lo+(hi-lo)/2,"diameter":width,
                "admitted":width<=tolerance,"route":self.route,
                "state_error":self.error,"numeric_expectation_error":numeric}


def prepare_affine(program,*,basis=0,max_coefficients=4096,max_work=10_000_000,
                   sparse_fallback=True,stop_error=.5):
    """Build a bounded numeric affine chart plus rigorous l2 error ledger.

    Dense arrays are used only when 2^rank(X axes) fits the coefficient
    budget. Otherwise sparse propagation can drop small amplitudes
    with a certified l2-norm error, or explicitly refuse.
    """
    if not isinstance(program,ContinuousProgram):raise ValueError("continuous program required")
    if type(basis) is not int or not 0<=basis<1<<program.n:raise ValueError("basis")
    if type(max_coefficients) is not int or not 1<=max_coefficients<=1<<20:raise ValueError("coefficient cap")
    if type(max_work) is not int or not 1<=max_work<=100_000_000:raise ValueError("work cap")
    if not isinstance(stop_error,(int,float)) or not math.isfinite(stop_error) or not 0<stop_error<=2:
        raise ValueError("error cap")
    rows,gens=_support(program);rank=len(gens)
    dense=rank<=max_coefficients.bit_length()-1
    route="affine_dense" if dense else "affine_sparse"
    if not dense and not sparse_fallback:
        return AffineState(program,rows,gens,basis,None,None,None,0.,route,0,0,0,"coefficient cap")
    if dense:
        size=1<<rank;real=np.zeros(size);imag=np.zeros(size);real[0]=1.
        indices=np.arange(size,dtype=np.uint64);sparse=None
    else:
        size=1;real=imag=None;sparse={0:(1.,0.)}
    err=0.;peak=size;work=discarded=0
    for p,a in program.rotations:
        m=size if dense else len(sparse)
        if work+2*m>max_work:
            return AffineState(program,rows,gens,basis,real,imag,sparse,err,route,peak,work,discarded,"work cap")
        u,v,phase=_local_pauli(p,rows,gens,basis)
        c,dc=_mid_radius(certified_trig(_half(a))[0])
        s,ds=_mid_radius(certified_trig(_half(a))[1])
        if dense:
            source=indices^np.uint64(u);sg=1-2*_parity(source,v)
            ar,ai=_rotate_components(real[source],imag[source],phase-1,sg)
            # Keep multiply and add separate (no fast-math reassociation).
            real=np.add(np.multiply(c,real),np.multiply(s,ar))
            imag=np.add(np.multiply(c,imag),np.multiply(s,ai))
            err=_norm_roundoff(err,c,s,dc,ds,size)
        else:
            out={}
            for j,(r,i) in sparse.items():
                a0,b0=out.get(j,(0.,0.));out[j]=(a0+c*r,b0+c*i)
                k=j^u;ar,ai=_scalar_phase(r,i,phase-1,-1 if (j&v).bit_count()&1 else 1)
                a0,b0=out.get(k,(0.,0.));out[k]=(a0+s*ar,b0+s*ai)
            err=_norm_roundoff(err,c,s,dc,ds,max(1,len(out)))
            out={k:v for k,v in out.items() if v!=(0.,0.)}
            if len(out)>max_coefficients:
                # Selection need not be exact; discarded norm bound must be.
                ordered=sorted(out.items(),key=lambda kv:(-math.hypot(*kv[1]),kv[0]))
                sparse=dict(ordered[:max_coefficients]);tail=0.
                for k,(r,i) in ordered[max_coefficients:]:
                    tail=_add(tail,_add(_prod(abs(r),abs(r)),_prod(abs(i),abs(i))))
                err=_add(err,_sqrt_upper(tail));discarded+=len(out)-len(sparse)
            else:sparse=out
            peak=max(peak,len(sparse))
        work+=2*m
        if not math.isfinite(err) or err>=stop_error:
            return AffineState(program,rows,gens,basis,real,imag,sparse,err,route,peak,work,discarded,"state error budget")
    if dense:
        real.setflags(write=False);imag.setflags(write=False)
    return AffineState(program,rows,gens,basis,real,imag,sparse,err,route,peak,work,discarded)
