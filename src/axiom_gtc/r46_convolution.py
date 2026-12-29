"""Exact polynomial convolution tensor over actual GF4096 and GF(2^24).

Compose field multiplication tensors with evaluation and interpolation.
All transforms are CNOT-linear; one native CCX per rank term into a disjoint
output bank. This is a Toom/evaluation construction, not a claim that FFT
asymptotics give a finite quantum speedup. Measured cleanup requires clean
initial output and exact replay of all runtime HMR mask phases.
"""
from functools import lru_cache
from collections import Counter
from .r45_projective import F, kmul, kinv, ktensor, Emitter
from .omega_tower_field import tensor as ftensor, term_xor, frame
from .r41_inplace_field import _linear


def _field(d):
    if d==12:return F.mul,F.inv,ftensor(12)
    if d==24:return kmul,kinv,ktensor()
    raise ValueError('actual field degree 12 or 24 required')


def _check(d,a,b):
    if d not in (12,24) or type(a) is not int or type(b) is not int or not 1<=a<=70 or not 1<=b<=70 or a+b-1>96:raise ValueError('bounded convolution shape')


def _powers(x,n,mul):
    out=[1]
    for _ in range(1,n):out.append(mul(out[-1],x))
    return out


@lru_cache(maxsize=32)
def interpolation(d,n):
    """Columns of exact inverse Vandermonde via independent Lagrange basis.
    Verify each coefficient of each field monomial, not sampled polynomials.
    """
    mul,inv,_=_field(d)
    if type(n) is not int or not 1<=n<=96:raise ValueError('point count')
    points=tuple(range(n));cols=[]
    for x in points:
        v=[1];den=1
        for y in points:
            if x==y:continue
            z=[0]*(len(v)+1)
            for i,c in enumerate(v):z[i]^=mul(c,y);z[i+1]^=c
            v=z;den=mul(den,x^y)
        cols.append(tuple(mul(c,inv(den)) for c in v))
    ps=[_powers(x,n,mul) for x in points]
    for j in range(n):
        y=[0]*n
        for p,col in zip(ps,cols):
            for i,c in enumerate(col):y[i]^=mul(p[j],c)
        if y!=[int(i==j) for i in range(n)]:raise ArithmeticError('Vandermonde certificate')
    return tuple(cols)


@lru_cache(maxsize=24)
def convolution_tensor(d,a,b,method='interpolation'):
    _check(d,a,b);mul,_,T=_field(d);n=a+b-1
    if method=='direct':
        return tuple((l<<(d*i),r<<(d*j),c<<(d*(i+j))) for i in range(a) for j in range(b) for l,r,c in T)
    if method!='interpolation':raise ValueError('method')
    I=interpolation(d,n);out=[]
    for x,col in enumerate(I):
        powers=_powers(x,max(a,b),mul)
        left=tuple(mul(1<<j,powers[i]) for i in range(a) for j in range(d));right=tuple(mul(1<<j,powers[i]) for i in range(b) for j in range(d))
        for l,r,c in T:
            L=sum(((v&l).bit_count()&1)<<j for j,v in enumerate(left));R=sum(((v&r).bit_count()&1)<<j for j,v in enumerate(right));O=sum(mul(z,c)<<(d*i) for i,z in enumerate(col))
            if not (L and R and O):raise ArithmeticError('zero rank term')
            out.append((L,R,O))
    return tuple(out)


def _wires(d,a,b,left,right,target):
    _check(d,a,b);left,right,target=map(tuple,(left,right,target));allw=left+right+target
    if (len(left),len(right),len(target))!=(d*a,d*b,d*(a+b-1)) or len(set(allw))!=len(allw) or any(type(q) is not int or q<0 for q in allw):raise ValueError('disjoint coefficient banks required')
    return left,right,target


def convolution_gates(d,a,b,left,right,target,method='interpolation'):
    left,right,target=_wires(d,a,b,left,right,target)
    for l,r,c in convolution_tensor(d,a,b,method):
        for o,q in _linear(term_xor(l,r,c,left,right,target)):yield o,q,()


def convolution_cleanup(d,a,b,left,right,target,builder,method='interpolation'):
    """Clean-target HMR uncompute. Requires target exactly equal to product."""
    left,right,target=_wires(d,a,b,left,right,target);mask,g=builder.hmr(target);yield from g
    for u,v,c in convolution_tensor(d,a,b,method):
        x,X=frame(u,left);y,Y=frame(v,right);p=tuple(mask[j] for j in range(len(target)) if c>>j&1)
        for o,q in _linear(X+Y):yield o,q,()
        yield 'PCZ',(x,y),p
        for o,q in _linear(Y[::-1]+X[::-1]):yield o,q,()


def tensor_apply(T,x,y):
    z=0
    for a,b,c in T:
        if (a&x).bit_count()&1 and (b&y).bit_count()&1:z^=c
    return z


def reference(d,A,B):
    mul,_,_=_field(d);z=[0]*(len(A)+len(B)-1)
    for i,x in enumerate(A):
        for j,y in enumerate(B):z[i+j]^=mul(x,y)
    return z


def convolution_cost(d,a,b,method='interpolation'):
    T=convolution_tensor(d,a,b,method);ccx=len(T);compute_cx=sum(2*(l.bit_count()+r.bit_count()+c.bit_count()-3) for l,r,c in T)
    phase_cx=sum(2*(l.bit_count()+r.bit_count()-2) for l,r,c in T)
    width=d*(2*(a+b)-1)
    return dict(width=width,clean_scratch=0,compute_ccx=ccx,compute_cx=compute_cx,
        coherent_uncompute_ccx=ccx,coherent_uncompute_cx=compute_cx,
        clean_measured_uncompute_ccx=0,clean_measured_uncompute_cx=phase_cx,
        hmr=d*(a+b-1),pcz=ccx,computed_product_scope='disjoint arbitrary-target XOR; measured cleanup requires clean target at entry')
