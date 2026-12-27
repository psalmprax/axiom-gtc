"""Exact modular phase certificates and numerical CRT Fourier execution.

Pairwise-coprime prime-power factors give the classical Good-Thomas/CRT
factorization of a finite cyclic Fourier transform. This is a transform
representation, not a discovery of primes, RH, or physical quantum advantage.
"""
from dataclasses import dataclass
from math import gcd,prod,isqrt
import numpy as np


def prime_powers(n):
    if type(n) is not int or n<2 or n>10_000_000:raise ValueError('bounded positive transform size')
    factors=[];p=2
    while p*p<=n:
        if n%p==0:
            power=1
            while n%p==0:n//=p;power*=p
            factors.append(power)
        p=3 if p==2 else p+2
    if n>1:factors.append(n)
    return tuple(factors)


@dataclass(frozen=True)
class CRTPlan:
    n:int
    factors:tuple
    inverses:tuple
    idempotents:tuple

    @classmethod
    def build(cls,n):
        factors=prime_powers(n)
        inv=tuple(pow(n//m,-1,m) for m in factors)
        e=tuple((n//m)*r for m,r in zip(factors,inv))
        if prod(factors)!=n or any(gcd(a,b)!=1 for i,a in enumerate(factors) for b in factors[i+1:]):
            raise AssertionError('CRT factorization')
        if any((e[i]*e[j]-(e[i] if i==j else 0))%n for i in range(len(e)) for j in range(len(e))):
            raise AssertionError('CRT idempotent certificate')
        return cls(n,factors,inv,e)

    def coordinates(self,x):
        if type(x) is not int or not 0<=x<self.n:raise ValueError('index')
        return tuple(x%m for m in self.factors)

    def merge(self,a):
        if len(a)!=len(self.factors) or any(type(q) is not int or not 0<=q<m for q,m in zip(a,self.factors)):
            raise ValueError('coordinates')
        return sum(q*e for q,e in zip(a,self.idempotents))%self.n

    def phase_exponent(self,x,y):
        a,b=self.coordinates(x),self.coordinates(y)
        return sum((self.n//m)*r*u*v for m,r,u,v in zip(self.factors,self.inverses,a,b))%self.n

    def quadratic_exponent(self,x,k):
        if type(k) is not int:raise ValueError('phase power')
        a=self.coordinates(x)
        return sum((self.n//m)*r*k*u*u for m,r,u in zip(self.factors,self.inverses,a))%self.n

    def permutation(self):
        grids=np.indices(self.factors,dtype=np.int64)
        return sum(e*g for e,g in zip(self.idempotents,grids))%self.n

    def cost(self):
        return {'dense_coefficients':self.n*self.n,'local_dense_coefficients':sum(m*m for m in self.factors),
                'dense_complex_terms':self.n*self.n,'separable_dense_complex_terms':self.n*sum(self.factors),
                'permutation_indices':self.n,'full_state_coefficients':self.n}


class CRTExecutor:
    """Reusable input coordinate map and local frequency permutations."""
    def __init__(self,plan,*,max_full_size=1_000_000):
        if type(max_full_size) is not int or not 1<=max_full_size<=1_000_000 or plan.n>max_full_size:
            raise ValueError('full CRT transform allocation cap')
        self.plan=plan;self.indices=plan.permutation()
        if len(np.unique(self.indices))!=plan.n:raise AssertionError('permutation')
        self.freq=tuple(np.arange(m,dtype=np.int64)*r%m for m,r in zip(plan.factors,plan.inverses))
        self._dense=None

    def prepare_local_dense(self):
        if self._dense is None:
            self._dense=tuple(np.exp(-2j*np.pi*np.outer(np.arange(m),np.arange(m))/m)/np.sqrt(m)
                              for m in self.plan.factors)
        return sum(m.nbytes for m in self._dense)

    def transform(self,data,*,inverse=False,local_dense=False):
        a=np.asarray(data,np.complex128)
        if a.shape!=(self.plan.n,) or not np.isfinite(a).all():raise ValueError('input state')
        v=a[self.indices]
        if local_dense:
            self.prepare_local_dense()
            for axis,mat in enumerate(self._dense):
                if inverse:mat=mat.conj()
                v=np.moveaxis(np.tensordot(mat,v,axes=(1,axis)),0,axis)
        else:
            v=(np.fft.ifftn if inverse else np.fft.fftn)(v,axes=tuple(range(v.ndim)),norm='ortho')
        for axis,w in enumerate(self.freq):v=np.take(v,w,axis=axis)
        out=np.empty_like(a);out[self.indices]=v
        return out

    def chirp(self,data,k):
        a=np.asarray(data,np.complex128)
        if a.shape!=(self.plan.n,) or not np.isfinite(a).all() or type(k) is not int:raise ValueError('chirp state')
        v=a[self.indices]
        for axis,(m,r) in enumerate(zip(self.plan.factors,self.plan.inverses)):
            z=np.exp(2j*np.pi*((k*r*np.arange(m,dtype=np.int64)**2)%m)/m)
            shape=[1]*v.ndim;shape[axis]=m;v=v*z.reshape(shape)
        out=np.empty_like(a);out[self.indices]=v;return out


def is_prime(x):
    return x>=2 and all(x%q for q in range(2,isqrt(x)+1))


def prime_phase(n):
    return np.array([-1 if is_prime(x) else 1 for x in range(n)],dtype=np.int8)


def separability_witness(plan):
    """Exact counterexample to a tensor product of independent prime phases."""
    if len(plan.factors)<2:return None
    s=prime_phase(plan.n)[plan.permutation()].reshape(plan.factors[0],-1)
    # Product rank one iff every 2x2 minor against first row/column vanishes.
    for i in range(1,s.shape[0]):
        for j in range(1,s.shape[1]):
            if int(s[0,0])*int(s[i,j])!=int(s[i,0])*int(s[0,j]):
                coords=[tuple(map(int,np.unravel_index(a,plan.factors))) for a in (0,j,i*s.shape[1],i*s.shape[1]+j)]
                return {'indices':[plan.merge(q) for q in coords],
                        'signs':[int(s[0,0]),int(s[0,j]),int(s[i,0]),int(s[i,j])],
                        'minor_products':[int(s[0,0])*int(s[i,j]),int(s[i,0])*int(s[0,j])]}
    return None

class CRTProductState:
    """Explicitly supplied separable CRT factors; no hidden rank assumption."""
    def __init__(self,plan,factors):
        self.plan=plan;self.factors=tuple(np.asarray(v,np.complex128).copy() for v in factors)
        if len(self.factors)!=len(plan.factors) or any(v.shape!=(m,) or not np.isfinite(v).all() for v,m in zip(self.factors,plan.factors)):
            raise ValueError('factor shape')
        if any(abs(float(np.vdot(v,v).real)-1)>1e-12 for v in self.factors):raise ValueError('normalized factor state')

    @property
    def stored_coefficients(self):return sum(len(v) for v in self.factors)

    def amplitude(self,index):
        return complex(prod(v[i] for v,i in zip(self.factors,self.plan.coordinates(index))))

    def transform(self):
        out=[np.fft.fft(v,norm='ortho')[(np.arange(m)*r)%m]
             for v,m,r in zip(self.factors,self.plan.factors,self.plan.inverses)]
        return CRTProductState(self.plan,out)

    def materialize(self,cap=1_000_000):
        if self.plan.n>cap:raise ValueError('full state materialization cap')
        return np.array([self.amplitude(i) for i in range(self.plan.n)])
