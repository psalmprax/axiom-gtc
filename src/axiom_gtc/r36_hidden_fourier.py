"""Proof-carrying Fourier chart of coset states in (Z/m Z)^n.

Generator matrix is supplied, so this is not a black-box HSP speedup.
Smith reduction over each prime-power CRT factor preserves an explicit
left/right invertible transform. Fourier support is its annihilator.
Signed integer coset superpositions use exact cyclotomic cancellation.
"""
from dataclasses import dataclass
from math import prod,sqrt
from functools import lru_cache
import random
import numpy as np
from .crt_fourier import CRTPlan

def _matrix(rows,n,mod):
    a=np.asarray(rows)
    if a.size==0:return np.zeros((0,n),np.int64)
    if a.ndim!=2 or a.shape[1]!=n or a.shape[0]>128 or not np.issubdtype(a.dtype,np.integer):
        raise ValueError("integer subgroup matrix required")
    return (a%mod).astype(np.int64)

def _prime(q):return next(p for p in range(2,q+1) if q%p==0)
def _val(a,p,q):
    if not a:return q
    v=1
    while a%p==0:a//=p;v*=p
    return v

@dataclass
class SmithWitness:
    modulus:int
    diagonal:np.ndarray
    left:np.ndarray
    left_inverse:np.ndarray
    right:np.ndarray
    right_inverse:np.ndarray

    @property
    def pivots(self):
        return tuple(int(self.diagonal[i,i]) for i in range(min(self.diagonal.shape)) if self.diagonal[i,i])

def smith_prime_power(rows,n,q):
    p=_prime(q);z=q
    while z%p==0:z//=p
    if z!=1:raise ValueError("not a prime-power factor")
    a=_matrix(rows,n,q);r=a.shape[0];u=np.eye(r,dtype=np.int64);ui=u.copy();v=np.eye(n,dtype=np.int64);vi=v.copy()
    for k in range(min(r,n)):
        sub=[(_val(int(a[i,j]),p,q),i,j) for i in range(k,r) for j in range(k,n) if a[i,j]]
        if not sub:break
        pivot,i,j=min(sub)
        a[[k,i]]=a[[i,k]];u[[k,i]]=u[[i,k]];ui[:,[k,i]]=ui[:,[i,k]]
        a[:,[k,j]]=a[:,[j,k]];v[:,[k,j]]=v[:,[j,k]];vi[[k,j]]=vi[[j,k]]
        unit=int(a[k,k])//pivot; inv=pow(unit,-1,q)
        a[k]=a[k]*inv%q;u[k]=u[k]*inv%q;ui[:,k]=ui[:,k]*unit%q
        for i in range(k+1,r):
            if a[i,k]%pivot:raise ArithmeticError("nondivisible pivot")
            c=int(a[i,k])//pivot
            if c:
                a[i]=(a[i]-c*a[k])%q;u[i]=(u[i]-c*u[k])%q;ui[:,k]=(ui[:,k]+c*ui[:,i])%q
        for j in range(k+1,n):
            if a[k,j]%pivot:raise ArithmeticError("nondivisible pivot")
            c=int(a[k,j])//pivot
            if c:
                a[:,j]=(a[:,j]-c*a[:,k])%q;v[:,j]=(v[:,j]-c*v[:,k])%q;vi[k]=(vi[k]+c*vi[j])%q
    out=SmithWitness(q,a,u,ui,v,vi)
    if not verify_smith(rows,n,out):raise ArithmeticError("Smith certificate rejected")
    return out

def verify_smith(rows,n,w):
    """Independent modular matrix identity / inverse / diagonal checks."""
    q=w.modulus
    try:
        if type(q) is not int or not 2<=q<=64:return False
        prime=_prime(q);z=q
        while z%prime==0:z//=prime
        if z!=1:return False
        g=_matrix(rows,n,q);r=g.shape[0];d=w.diagonal
        if d.shape!=g.shape or not np.issubdtype(d.dtype,np.integer):return False
        for a,b,k in ((w.left,w.left_inverse,r),(w.right,w.right_inverse,n)):
            if a.shape!=(k,k) or b.shape!=(k,k) or not np.issubdtype(a.dtype,np.integer) or not np.issubdtype(b.dtype,np.integer):return False
            if np.any(a<0) or np.any(a>=q) or np.any(b<0) or np.any(b>=q):return False
            if not np.array_equal(a@b%q,np.eye(k,dtype=np.int64)) or not np.array_equal(b@a%q,np.eye(k,dtype=np.int64)):return False
        if not np.array_equal((w.left@g%q)@w.right%q,d):return False
        if np.any(d<0) or np.any(d>=q):return False
        p=_prime(q);last=1;seen_zero=False
        for i in range(r):
            for j in range(n):
                if i!=j and d[i,j]:return False
        for i in range(min(r,n)):
            x=int(d[i,i])
            if not x:seen_zero=True;continue
            if seen_zero or x%last or _val(x,p,q)!=x:return False
            last=x
        return True
    except (ValueError,TypeError,AttributeError,OverflowError):return False

def _divide(a,b):
    a=list(a)
    for k in range(len(a)-len(b),-1,-1):
        c=a[k+len(b)-1]
        for j,v in enumerate(b):a[k+j]-=c*v
    return a[:len(b)-1]
def _quotient(a,b):
    a=list(a);out=[0]*(len(a)-len(b)+1)
    for k in range(len(out)-1,-1,-1):
        c=a[k+len(b)-1];out[k]=c
        for j,v in enumerate(b):a[k+j]-=c*v
    if any(a):raise ArithmeticError("inexact cyclotomic division")
    return out
@lru_cache(maxsize=64)
def cyclotomic(m):
    if not 1<=m<=64:raise ValueError("bounded cyclotomic degree")
    a=[-1]+[0]*(m-1)+[1]
    for k in range(1,m):
        if m%k==0:a=_quotient(a,cyclotomic(k))
    return tuple(a)

class HiddenFourierChart:
    """Normalized real signed sums of orthogonal coset states."""
    def __init__(self,m,n,generators,cosets):
        if type(m) is not int or not 2<=m<=64 or type(n) is not int or not 1<=n<=128:
            raise ValueError("bounded modulus/sites")
        self.modulus=m;self.n=n;self.generators=_matrix(generators,n,m)
        self.crt=CRTPlan.build(m)
        self.factors=tuple(smith_prime_power(self.generators,n,q) for q in self.crt.factors)
        self.group_size=m**n
        self.subgroup_size=prod(prod(w.modulus//p for p in w.pivots) for w in self.factors)
        self.support_size=self.group_size//self.subgroup_size
        assert prod(prod(w.pivots)*w.modulus**(n-len(w.pivots)) for w in self.factors)==self.support_size
        cs={}
        for i,(shift,weight) in enumerate(cosets):
            if i>=256 or type(weight) is not int or abs(weight)>10**9:raise ValueError("coset budget")
            shift=self._vec(shift);key=self.coset_label(shift)
            if key not in cs:cs[key]=[shift,0]
            cs[key][1]+=weight
        self.cosets=tuple((a,w) for a,w in cs.values() if w)
        if not self.cosets:raise ValueError("zero state")
        self.norm2=sum(w*w for _,w in self.cosets)

    def _vec(self,x):
        a=np.asarray(x)
        if a.shape!=(self.n,) or not np.issubdtype(a.dtype,np.integer):raise ValueError("integer site vector")
        return (a%self.modulus).astype(np.int64)

    def coset_label(self,x):
        x=self._vec(x);out=[]
        for w in self.factors:
            z=x@w.right%w.modulus
            for i,p in enumerate(w.pivots):z[i]%=p
            out.extend(int(v) for v in z)
        return tuple(out)

    def annihilates(self,k):
        k=self._vec(k);return not np.any(self.generators@k%self.modulus)

    def sample_character(self,rng):
        """Uniform exact character in H-perp, without enumerating its support."""
        residues=[]
        for w in self.factors:
            q=w.modulus;ys=[rng.randrange(p)*(q//p) for p in w.pivots]
            ys.extend(rng.randrange(q) for _ in range(self.n-len(ys)))
            residues.append(w.right@np.asarray(ys,np.int64)%q)
        return sum(e*y for e,y in zip(self.crt.idempotents,residues))%self.modulus

    def phase_polynomial(self,k):
        k=self._vec(k)
        if not self.annihilates(k):return (0,)*(len(cyclotomic(self.modulus))-1)
        coeff=[0]*self.modulus
        for x,w in self.cosets:coeff[int(x@k%self.modulus)]+=w
        return tuple(_divide(coeff,cyclotomic(self.modulus)))

    def amplitude(self,k):
        poly=self.phase_polynomial(k);phase=np.exp(2j*np.pi/self.modulus)
        return sum(c*phase**i for i,c in enumerate(poly))/sqrt(self.support_size*self.norm2)

    def sample_fourier_exact(self,rng,max_attempts=10000):
        """Exact integer rejection probability for orders 2,3,4,6.
        A single normalized coset is uniform for every admitted modulus.
        """
        if len(self.cosets)==1:return self.sample_character(rng),1
        m=self.modulus
        if m not in (2,3,4,6):raise ValueError("exact nonuniform sampling unsupported for this order")
        envelope=sum(abs(w) for _,w in self.cosets)**2
        for t in range(1,max_attempts+1):
            k=self.sample_character(rng);poly=self.phase_polynomial(k)
            if m==2:num=poly[0]**2
            else:
                x,y=poly
                num=x*x+y*y+(-x*y if m==3 else x*y if m==6 else 0)
            if not 0<=num<=envelope:raise ArithmeticError("rejection envelope")
            if rng.randrange(envelope)<num:return k,t
        raise RuntimeError("sampling cap: no unverified fallback")

    def affine_solution(self,rhs):
        """One certified solution of G*x=rhs, or exact modular obstruction.

        This certifies syndrome feasibility; it is not a minimum-weight/noisy decoder.
        """
        b=np.asarray(rhs)
        if b.shape!=(self.generators.shape[0],) or not np.issubdtype(b.dtype,np.integer):
            raise ValueError("integer syndrome dimension")
        b=b%self.modulus;residues=[]
        for w in self.factors:
            q=w.modulus;z=w.left@(b%q)%q;y=np.zeros(self.n,np.int64);piv=w.pivots
            for i,p in enumerate(piv):
                if z[i]%p:return None,dict(factor=q,row=i,rhs=int(z[i]),divisor=p)
                y[i]=z[i]//p
            for i in range(len(piv),len(z)):
                if z[i]:return None,dict(factor=q,row=i,rhs=int(z[i]),divisor=q)
            residues.append(w.right@y%q)
        x=sum(e*y for e,y in zip(self.crt.idempotents,residues))%self.modulus
        if not np.array_equal(self.generators@x%self.modulus,b):raise ArithmeticError("affine solution verification")
        return x,None

    def affine_sample(self,rhs,rng):
        x,obstruction=self.affine_solution(rhs)
        if x is None:return None,obstruction
        y=(x+self.sample_character(rng))%self.modulus
        if not np.array_equal(self.generators@y%self.modulus,np.asarray(rhs)%self.modulus):
            raise ArithmeticError("affine sample")
        return y,None
