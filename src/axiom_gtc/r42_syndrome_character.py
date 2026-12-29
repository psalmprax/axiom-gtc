"""Exploit the exact syndrome-character subspace before nonlinear decoding.

For S_k=sum_j e_j*x_j^(k+1), trace-linear phase with coefficient
F(x)=sum_k u_k*x^(k+1) is exactly Tr(sum_k u_k*S_k).  An arbitrary
mask is decomposed into a syndrome character plus residual; interpolation
on n anchors proposes F but full field verification determines the
residual.  No assertion that arbitrary/random masks are low-degree.
"""
from functools import lru_cache
from random import Random
from .r41_series_transcript import Field

def trace(x,f):
    acc=0
    for _ in range(f.d):acc^=x;x=f.square(x)
    if acc not in (0,1):raise ArithmeticError('trace')
    return acc

@lru_cache(None)
def dual_tables(d):
    f=Field(d)
    forward=tuple(sum(trace(f.mul(x,1<<i),f)<<i for i in range(d)) for x in range(f.size))
    if len(set(forward))!=f.size:raise ArithmeticError('dual map')
    reverse=[0]*f.size
    for i,x in enumerate(forward):reverse[x]=i
    return forward,tuple(reverse)

def eval_poly(p,x,f):
    y=0
    for c in reversed(p):y=f.mul(y,x)^c
    return y

def interpolate(xs,ys,f):
    if len(xs)!=len(ys) or len(set(xs))!=len(xs):raise ValueError('distinct anchors')
    a=list(ys)
    for k in range(1,len(a)):
        for j in range(len(a)-1,k-1,-1):a[j]=f.mul(a[j]^a[j-1],f.inv(xs[j]^xs[j-k]))
    p=[]
    for j in range(len(a)-1,-1,-1):
        q=[0]*(len(p)+1)
        for k,v in enumerate(p):q[k]^=f.mul(v,xs[j]);q[k+1]^=v
        q[0]^=a[j];p=q
    return p

def propose(masks,n,d,panels=8,seed=42121):
    f=Field(d);fw,rv=dual_tables(d)
    if len(masks)!=f.order or not 1<=n<=f.order or any(type(m) is not int or not 0<=m<f.size for m in masks):raise ValueError('mask configuration')
    xs=f.anti[:f.order];ys=[f.mul(rv[m],f.inv(x)) for m,x in zip(masks,xs)]
    best=(sum(bool(x) for x in masks),[0]*n,list(masks))
    rng=Random(seed)
    for i in range(panels):
        anchors=list(range(n)) if i==0 else rng.sample(range(f.order),n)
        p=interpolate([xs[j] for j in anchors],[ys[j] for j in anchors],f)
        r=[mask^fw[f.mul(x,eval_poly(p,x,f))] for mask,x in zip(masks,xs)]
        count=sum(bool(x) for x in r)
        if count<best[0]:best=(count,p,r)
        if count==0:break
    return best[1],best[2]

def linear_phase(syndrome,coeff,d):
    fw,_=dual_tables(d)
    if len(syndrome)!=len(coeff):raise ValueError('length')
    return sum((s&fw[u]).bit_count() for s,u in zip(syndrome,coeff))&1

def linear_gates(coeff,d):
    fw,_=dual_tables(d)
    for k,u in enumerate(coeff):
        for j in range(d):
            if fw[u]>>j&1:yield 'Z',(d*k+j,)

def validate_decomposition(masks,coeff,residual,d):
    f=Field(d);fw,_=dual_tables(d)
    return len(masks)==len(residual)==f.order and all(mask==r^fw[f.mul(x,eval_poly(coeff,x,f))] for mask,r,x in zip(masks,residual,f.anti))
