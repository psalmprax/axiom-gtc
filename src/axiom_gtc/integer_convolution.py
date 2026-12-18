"""Exact bounded signed integer convolution via two NTT primes and CRT.

Both moduli fit signed int64 products. The coefficient range is checked
before execution; centered CRT recovery is unique, not an FFT heuristic.
"""
from functools import lru_cache
import numpy as np
P=998244353
Q=1004535809
MOD=P*Q
@lru_cache(maxsize=32)
def _plan(n,p,inverse):
    if n<1 or n>16384 or n&(n-1) or (p-1)%n:raise ValueError('NTT shape')
    ids=np.arange(n,dtype=np.int64);rev=np.zeros(n,np.int64)
    for _ in range(n.bit_length()-1):rev=(rev<<1)|(ids&1);ids>>=1
    stages=[];k=2
    while k<=n:
        root=pow(3,(p-1)//k,p)
        if inverse:root=pow(root,-1,p)
        stages.append(np.array([pow(root,i,p) for i in range(k//2)],np.int64));k*=2
    return rev,tuple(stages)
def _ntt(a,p,inverse=False):
    n=a.shape[-1];rev,stages=_plan(n,p,inverse);z=np.ascontiguousarray(a[...,rev]%p)
    for w in stages:
        h=len(w);v=z.reshape(-1,n//(2*h),2,h);a0=v[:,:,0,:].copy();b=v[:,:,1,:]*w%p
        v[:,:,0,:]=(a0+b)%p;v[:,:,1,:]=(a0-b)%p
    if inverse:z=z*pow(n,-1,p)%p
    return z
@lru_cache(maxsize=32)
def _kernel_spectrum(raw,n,p):
    k=np.frombuffer(raw,dtype=np.int64)
    b=np.zeros((1,n),np.int64);b[0,:len(k)]=k
    z=_ntt(b,p)
    return np.frombuffer(z.tobytes(),dtype=np.int64).reshape(z.shape)
def convolve(x,k):
    if type(x) is not np.ndarray or x.dtype!=np.int64 or x.ndim!=2 or not 1<=len(x)<=256 or not 1<=x.shape[1]<=4096 or type(k) is not np.ndarray or k.ndim!=1 or k.dtype!=np.int64 or not 1<=len(k)<=8192:raise ValueError('convolution domain')
    if np.any(x<-32768) or np.any(x>32767) or np.any(k<-128) or np.any(k>127):raise ValueError('coefficient bound')
    bound=int(np.abs(x).max())*int(np.abs(k).sum())
    size=x.shape[1]+len(k)-1;n=1<<(size-1).bit_length()
    if bound>=MOD//2 or n>16384:raise OverflowError('CRT uniqueness')
    # Cache only the small immutable kernel spectrum, never activations.
    a=np.zeros((len(x),n),np.int64);a[:,:x.shape[1]]=x
    raw=k.tobytes()
    def run(p):return _ntt(_ntt(a,p)*_kernel_spectrum(raw,n,p)%p,p,True)[:,:size]
    u=run(P)
    if 2*bound<P:
        return np.where(u>P//2,u-P,u)
    v=run(Q);z=u+P*((v-u)*pow(P,-1,Q)%Q)
    return np.where(z>MOD//2,z-MOD,z)
def toeplitz(x,k,o):
    n=x.shape[1]
    if len(k)!=n+o-1:raise ValueError('Toeplitz shape')
    return convolve(x,k)[:,n-1:n-1+o]
def circulant(x,k):
    n=x.shape[1]
    if len(k)!=n:raise ValueError('circulant shape')
    z=convolve(x,k);out=z[:,:n].copy();out[:,:n-1]+=z[:,n:];return out
