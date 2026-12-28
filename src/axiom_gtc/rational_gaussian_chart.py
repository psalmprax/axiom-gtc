"""Exact rational Gaussian-state geometry; no Fock truncation.

Coordinates (q0,p0,q1,p1,...), hbar=1. Pure vacuum/affine symplectic evolution.
Only real rational symplectic maps admitted. Global phases and non-Gaussian
superpositions are outside this chart.
"""
from fractions import Fraction as F
from numbers import Integral

def _f(x):
    if not isinstance(x,(Integral,F)):raise ValueError("exact rational inputs only")
    return F(int(x)) if isinstance(x,Integral) else x

def _omega(n):
    return [[F(1 if i%2==0 and j==i+1 else -1 if i%2==1 and j==i-1 else 0)
             for j in range(2*n)] for i in range(2*n)]

def _transpose(m):return [list(x) for x in zip(*m)]
def _mul(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def _identity(n): return [[F(i==j) for j in range(n)] for i in range(n)]

class RationalGaussianChart:
    def __init__(self,modes):
        if not isinstance(modes,Integral) or not 1<=modes<=128:raise ValueError("mode count outside 1..128")
        self.modes=int(modes);self.mean=[F(0)]*(2*modes);self.cov=[[v/2 for v in row] for row in _identity(2*modes)]
        self.certified_maps=0

    def transform(self,modes,matrix,displacement=None):
        sites=tuple(modes)
        if not sites or len(sites)!=len(set(sites)) or any(not isinstance(i,Integral) or not 0<=i<self.modes for i in sites):raise ValueError("invalid mode subset")
        k=len(sites)*2;idx=[j for i in sites for j in (2*i,2*i+1)]
        m=[[_f(x) for x in row] for row in matrix]
        if len(m)!=k or any(len(row)!=k for row in m):raise ValueError("local matrix shape")
        if _mul(_mul(m,_omega(k//2)),_transpose(m))!=_omega(k//2):raise ValueError("non-symplectic map")
        delta=[F(0)]*k if displacement is None else [_f(x) for x in displacement]
        if len(delta)!=k:raise ValueError("local displacement shape")
        # Update selected rows and selected columns only, so no dense global map.
        old=self.cov;tmp=[row.copy() for row in old]
        for j,i in enumerate(idx):
            tmp[i]=[sum(m[j][l]*old[idx[l]][c] for l in range(k)) for c in range(len(old))]
        out=[row.copy() for row in tmp]
        for j,i in enumerate(idx):
            for r in range(len(old)):
                out[r][i]=sum(tmp[r][idx[l]]*m[j][l] for l in range(k))
        mu=self.mean.copy()
        for j,i in enumerate(idx):mu[i]=sum(m[j][l]*self.mean[idx[l]] for l in range(k))+delta[j]
        self.mean,self.cov=mu,out;self.certified_maps+=1

    def pure_certificate(self):
        o=_omega(self.modes)
        return _mul(_mul(self.cov,o),self.cov)==[[v/4 for v in row] for row in o]

    def photon_number(self,mode):
        if not 0<=mode<self.modes:raise ValueError("mode")
        q,p=2*mode,2*mode+1
        return (self.cov[q][q]+self.cov[p][p]+self.mean[q]**2+self.mean[p]**2-1)/2

def squeezed_fock_tail(s,eps=F(1,10**8)):
    """Find a certified cutoff using geometric domination of exact even probabilities."""
    s=_f(s);eps=_f(eps)
    if s<1 or not 0<eps<1:raise ValueError("squeeze or tolerance")
    t=(s*s-1)/(s*s+1);q=t*t;invcosh=2/(s+1/s)
    if q==0:return 0,F(0)
    # P(2k)=C(2k,k)/4**k * invcosh*q**k <= invcosh*q**k.
    # Exponent doubling/binary search checks rational inequalities exactly.
    def bound(k):return invcosh*q**(k+1)/(1-q)
    low,high=0,1
    while bound(high)>eps:
        high*=2
        if high>1_000_000:raise MemoryError("tail certificate exponent budget")
    while low<high:
        mid=(low+high)//2
        if bound(mid)<=eps:high=mid
        else:low=mid+1
    return 2*low,bound(low)
