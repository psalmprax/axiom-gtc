"""Finite dense Walsh posterior for independent categorical XOR faults.

Each physical location has a small exact signature subspace (rank <=4 for
a two-qubit Pauli channel). Its log characteristic function is transformed
locally, embedded in a global Fourier coefficient vector, and accumulated.
One global transform/exponential/inverse transform reconstructs the joint
syndrome/logical distribution. Float64 numerical reconstruction, not an
exact rational certificate. Bounded by total signature dimension.
"""
from fractions import Fraction
import numpy as np

def require(ok,msg):
    if not ok:raise ValueError(msg)

def fwht(v):
    require(v.ndim==1 and len(v)>0 and len(v)&(len(v)-1)==0,"power of two")
    h=1
    while h<len(v):
        a=v.reshape(-1,2,h)
        l=a[:,0,:].copy()
        a[:,0,:]+=a[:,1,:]
        a[:,1,:]=l-a[:,1,:]
        h*=2
    return v

def posterior(locations,n,obs,max_bits=25):
    require(type(n)is int and type(obs)is int and n>=0 and obs>0 and n+obs<=max_bits<=25,
            "posterior dimension budget")
    size=1<<(n+obs);coeff=np.zeros(size,dtype=np.float64)
    for loc in locations:
        # Enumerate small signature span and coordinate mapping.
        indices={0:0}
        for mask,p in loc:
            require(type(mask)is int and 0<=mask<size and 0<=p<=1,"fault alternative")
            if mask not in indices:
                coord=len(indices)
                indices.update({k^mask:v+coord for k,v in list(indices.items())})
                require(len(indices)<=16,"local signature rank exceeds four")
        prob=np.zeros(len(indices))
        total=sum((p for _,p in loc),Fraction())
        require(0<=total<=1,"categorical probability")
        prob[0]=float(1-total)
        for mask,p in loc:prob[indices[mask]]+=float(p)
        char=fwht(prob)
        require(np.min(char)>0,"nonpositive characteristic factor unsupported")
        local=fwht(np.log(char))/len(char)
        for mask,i in indices.items():coeff[mask]+=local[i]
    fwht(coeff)
    require(np.max(coeff)<1e-8,"characteristic positivity or normalization")
    np.exp(coeff,out=coeff);fwht(coeff);coeff/=size
    negative=float(-np.minimum(coeff,0).sum());mass=float(coeff.sum())
    require(abs(mass-1)<1e-7 and negative<1e-7,"posterior numerical error")
    np.maximum(coeff,0,out=coeff);coeff/=coeff.sum()
    matrix=coeff.reshape(1<<obs,1<<n)
    decision=np.argmax(matrix,axis=0).astype(np.uint8 if obs<=8 else np.uint32)
    success=float(matrix.max(axis=0).sum())
    return matrix,decision,dict(bits=n+obs,states=size,negative_mass=negative,pre_normalization_mass=mass,
                                modeled_bayes_failure=max(0.,1-success))
