"""Chunked in-place affine chart: keep state coefficients, stream scratch.

Pair each index with its Pauli-translated partner. Each unordered pair is
updated simultaneously from its old values. This retains the R23 exact
coordinate chart and norm-error certificate while reducing temporary
allocations. Full-rank large state support still costs 2^rank coefficients.
"""
from dataclasses import dataclass
import math
import numpy as np
from .continuous_heisenberg import ContinuousProgram,certified_trig,_up,_down
from .certified_affine_state import (
    AffineState,_support,_local_pauli,_mid_radius,_half,_parity,_rotate_components,
    _norm_roundoff,_add,_prod,_gamma,_ETA,prepare_affine,
)

@dataclass
class StreamedAffineState(AffineState):
    chunk:int=512

    def expectation(self,x,z=0,*,tolerance=1e-8):
        if self.refusal or self.sparse is not None:
            return super().expectation(x,z,tolerance=tolerance)
        if not isinstance(tolerance,(int,float)) or not math.isfinite(tolerance) or not 0<=tolerance<=2:
            raise ValueError("tolerance")
        p,sign=self.program.observable(x,z)
        local=_local_pauli(p,self.rows,self.generators,self.basis)
        if local is None:
            return {"lower":0.,"upper":0.,"estimate":0.,"diameter":0.,"admitted":True,
                    "route":self.route,"exact_support_zero":True,"state_error":self.error}
        u,v,phase=local;n=len(self.real);total=0.
        for start in range(0,n,self.chunk):
            idx=np.arange(start,min(start+self.chunk,n),dtype=np.uint64)
            src=idx^np.uint64(u);sg=1-2*_parity(src,v)
            a,b=_rotate_components(self.real[src],self.imag[src],phase,sg)
            total+=float(np.sum(self.real[idx]*a+self.imag[idx]*b,dtype=np.float64))
        norm=_add(1.,self.error)
        numeric=_add(_prod(_gamma(2*n+4),_prod(norm,norm)),_prod(64.*n,_ETA))
        radius=_add(_add(_prod(2.,self.error),_prod(self.error,self.error)),numeric)
        total*=sign
        lo=max(-1.,_down(total-radius));hi=min(1.,_up(total+radius))
        if lo>hi:raise ArithmeticError("empty physical observable enclosure")
        width=_up(hi-lo) if lo!=hi else 0.
        return {"lower":lo,"upper":hi,"estimate":lo+(hi-lo)/2,"diameter":width,
                "admitted":width<=tolerance,"route":self.route,"state_error":self.error,
                "numeric_expectation_error":numeric}


def prepare_streamed_affine(program,*,basis=0,max_coefficients=4096,chunk=256,max_work=10_000_000,stop_error=.5):
    """Dense affine state with bounded pair/chunk scratch, preserving error."""
    if not isinstance(program,ContinuousProgram):raise ValueError("continuous program required")
    if type(basis) is not int or not 0<=basis<1<<program.n:raise ValueError("basis")
    if type(max_coefficients) is not int or not 1<=max_coefficients<=1<<20 or type(chunk) is not int or not 1<=chunk<=65536:raise ValueError("coefficient/chunk cap")
    if type(max_work) is not int or not 1<=max_work<=100_000_000 or not math.isfinite(stop_error) or not 0<stop_error<=2:
        raise ValueError("work or error cap")
    rows,gens=_support(program);rank=len(gens)
    if rank>max_coefficients.bit_length()-1:
        return prepare_affine(program,basis=basis,max_coefficients=max_coefficients,max_work=max_work,stop_error=stop_error)
    size=1<<rank;real=np.zeros(size);imag=np.zeros(size);real[0]=1.
    err=0.;work=0
    for p,a in program.rotations:
        if work+2*size>max_work:
            return StreamedAffineState(program,rows,gens,basis,real,imag,None,err,"affine_streamed",size,work,0,"work cap",chunk)
        u,v,phase=_local_pauli(p,rows,gens,basis)
        C,S=certified_trig(_half(a));c,dc=_mid_radius(C);s,ds=_mid_radius(S)
        if u==0:
            # Diagonal action: no partner, each chunk reads both components
            # before assigning either component.
            for start in range(0,size,chunk):
                ix=np.arange(start,min(size,start+chunk),dtype=np.uint64);r=real[ix];i=imag[ix]
                a0,b0=_rotate_components(r,i,phase-1,1-2*_parity(ix,v))
                real[ix]=np.add(c*r,s*a0);imag[ix]=np.add(c*i,s*b0)
        else:
            pivot=(u&-u).bit_length()-1;low=np.uint64((1<<pivot)-1)
            for start in range(0,size//2,chunk):
                j=np.arange(start,min(size//2,start+chunk),dtype=np.uint64)
                left=(j&low)|((j&~low)<<np.uint64(1))
                right=left^np.uint64(u)
                r0,i0=real[left],imag[left];r1,i1=real[right],imag[right]
                a0,b0=_rotate_components(r1,i1,phase-1,1-2*_parity(right,v))
                a1,b1=_rotate_components(r0,i0,phase-1,1-2*_parity(left,v))
                real[left]=np.add(c*r0,s*a0);imag[left]=np.add(c*i0,s*b0)
                real[right]=np.add(c*r1,s*a1);imag[right]=np.add(c*i1,s*b1)
        err=_norm_roundoff(err,c,s,dc,ds,size);work+=2*size
        if not math.isfinite(err) or err>=stop_error:
            return StreamedAffineState(program,rows,gens,basis,real,imag,None,err,"affine_streamed",size,work,0,"error budget",chunk)
    real.setflags(write=False);imag.setflags(write=False)
    return StreamedAffineState(program,rows,gens,basis,real,imag,None,err,"affine_streamed",size,work,0,None,chunk)
