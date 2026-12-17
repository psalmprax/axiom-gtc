"""Exact rational forward magnitude/error bounds for a restricted DAG.

For finite real arithmetic with elementwise infinity norm. Does not
certify IEEE floating-point rounding or arbitrary transformer graphs. No measured local proxy is treated as a global proof.
"""
from fractions import Fraction
from dataclasses import dataclass
import math

def _q(x):
    if type(x) not in (int,float,Fraction) or type(x) is float and not math.isfinite(x):raise ValueError('finite rational')
    v=Fraction(x)
    if max(v.numerator.bit_length(),v.denominator.bit_length())>2048:raise ValueError('rational budget')
    return v
def _mat(a):
    if type(a) is not tuple or not 1<=len(a)<=128 or any(type(r) is not tuple or not 1<=len(r)<=128 or len(r)!=len(a[0]) for r in a):raise ValueError('matrix shape')
    return tuple(tuple(_q(x) for x in r) for r in a)
def _norm(a):return max(sum(abs(x) for x in r) for r in a)
@dataclass(frozen=True)
class BoundNode:
    op:str
    a:int
    b:object=None
    reference:object=None
    approximation:object=None
@dataclass(frozen=True)
class Bound:
    magnitude:Fraction
    error:Fraction
    width:int

def certify_graph(input_width,input_radius,input_error,nodes,*,dyadic_bits=None):
    if type(input_width) is not int or not 1<=input_width<=128 or type(nodes) is not tuple or len(nodes)>128:raise ValueError('graph domain')
    if dyadic_bits is not None and (type(dyadic_bits) is not int or not 1<=dyadic_bits<=128):raise ValueError('dyadic rounding policy')
    def up(v):
        if dyadic_bits is None:return v
        s=1<<dyadic_bits
        return Fraction(-((-v.numerator*s)//v.denominator),s)
    r,e=_q(input_radius),_q(input_error)
    if min(r,e)<0:raise ValueError('negative bound')
    z=[Bound(r,e,input_width)]
    for i,n in enumerate(nodes,1):
        if type(n) is not BoundNode or type(n.a) is not int or not 0<=n.a<i:raise ValueError('graph topology')
        a=z[n.a];m,e=a.magnitude,a.error
        if n.op in ('linear','affine'):
            if n.op=='affine':
                if any(type(t) is not tuple or len(t)!=2 for t in (n.reference,n.approximation)):raise ValueError('affine contract')
                w,b=n.reference;v,bh=n.approximation;w,v=_mat(w),_mat(v)
                if any(type(t) is not tuple or len(t)!=len(w) for t in (b,bh)):raise ValueError('bias width')
                b,bh=tuple(map(_q,b)),tuple(map(_q,bh))
                bm=max(map(abs,b));be=max(abs(x-y) for x,y in zip(b,bh))
            else:w,v=_mat(n.reference),_mat(n.approximation);bm=be=0
            if len(w)!=len(v) or len(w[0])!=a.width or len(v[0])!=a.width:raise ValueError('linear shape')
            d=tuple(tuple(x-y for x,y in zip(wr,vr)) for wr,vr in zip(w,v))
            c=Bound(_norm(w)*m+bm,_norm(v)*e+_norm(d)*m+be,len(w))
        elif n.op=='relu':c=Bound(m,e,a.width)
        elif n.op=='gelu':
            # |GELU(x)| <= |x|; |Phi(x)+x phi(x)| <= 2.
            c=Bound(m,2*e,a.width)
        elif n.op=='layernorm':
            # reference = (gamma, beta, epsilon, positive rational lower bound on sqrt(epsilon)).
            # approximation = (gamma_hat,beta_hat), identical epsilon.
            if type(n.reference) is not tuple or len(n.reference)!=4 or type(n.approximation) is not tuple or len(n.approximation)!=2:raise ValueError('normalization contract')
            g,b,eps,root=n.reference;gh,bh=n.approximation
            if any(type(t) is not tuple or len(t)!=a.width for t in (g,b,gh,bh)):raise ValueError('normalization width')
            g,b,gh,bh=map(lambda t:tuple(_q(x) for x in t),(g,b,gh,bh))
            eps,root=_q(eps),_q(root)
            if eps<=0 or root<=0 or root*root>eps:raise ValueError('epsilon lower bound')
            # Centered vector has norm <= sqrt(d) <= d.  Reverse triangle
            # inequality on augmented RMS norm controls normalization.
            d=a.width;mag=max(abs(x)*d+abs(y) for x,y in zip(g,b))
            err=max(abs(x)*2*(1+d)*e/root+abs(x-y)*d+abs(u-v) for x,y,u,v in zip(gh,g,bh,b))
            c=Bound(mag,err,d)
        elif n.op=='attention':
            # Query/key/value bounds are per element, uniform over tokens.
            # Same causal mask and scaling in both models. Scale upper bound
            # supplied as exact rational; softmax infinity-to-L1 Lipschitz <=2.
            if type(n.b) is not tuple or len(n.b)!=2 or any(type(j) is not int or not 0<=j<i for j in n.b):raise ValueError('attention topology')
            k,v=(z[j] for j in n.b);scale=_q(n.reference)
            if k.width!=a.width or scale<=0:raise ValueError('attention domain')
            score_error=scale*a.width*(m*k.error+k.magnitude*e+e*k.error)
            c=Bound(v.magnitude,v.error+2*v.magnitude*score_error,v.width)
        elif n.op in ('add','hadamard'):
            if type(n.b) is not int or not 0<=n.b<i:raise ValueError('graph topology')
            b=z[n.b]
            if a.width!=b.width:raise ValueError('binary shape')
            c=Bound(m+b.magnitude,e+b.error,a.width) if n.op=='add' else Bound(m*b.magnitude,m*b.error+b.magnitude*e+e*b.error,a.width)
        else:raise ValueError('unsupported graph operation')
        c=Bound(up(c.magnitude),up(c.error),c.width)
        _q(c.magnitude);_q(c.error);z.append(c)
    return tuple(z)
