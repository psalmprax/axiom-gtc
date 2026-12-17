"""Exact rational forward magnitude/error bounds for a restricted DAG.

For finite real arithmetic with elementwise infinity norm. Does not
certify IEEE floating-point rounding, softmax, normalization or arbitrary
transformer graphs. No measured local proxy is treated as a global proof.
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

def certify_graph(input_width,input_radius,input_error,nodes):
    if type(input_width) is not int or not 1<=input_width<=128 or type(nodes) is not tuple or len(nodes)>128:raise ValueError('graph domain')
    r,e=_q(input_radius),_q(input_error)
    if min(r,e)<0:raise ValueError('negative bound')
    z=[Bound(r,e,input_width)]
    for i,n in enumerate(nodes,1):
        if type(n) is not BoundNode or type(n.a) is not int or not 0<=n.a<i:raise ValueError('graph topology')
        a=z[n.a];m,e=a.magnitude,a.error
        if n.op=='linear':
            w,v=_mat(n.reference),_mat(n.approximation)
            if len(w)!=len(v) or len(w[0])!=a.width or len(v[0])!=a.width:raise ValueError('linear shape')
            d=tuple(tuple(x-y for x,y in zip(wr,vr)) for wr,vr in zip(w,v))
            c=Bound(_norm(w)*m,_norm(v)*e+_norm(d)*m,len(w))
        elif n.op=='relu':c=Bound(m,e,a.width)
        elif n.op in ('add','hadamard'):
            if type(n.b) is not int or not 0<=n.b<i:raise ValueError('graph topology')
            b=z[n.b]
            if a.width!=b.width:raise ValueError('binary shape')
            c=Bound(m+b.magnitude,e+b.error,a.width) if n.op=='add' else Bound(m*b.magnitude,m*b.error+b.magnitude*e+e*b.error,a.width)
        else:raise ValueError('unsupported graph operation')
        _q(c.magnitude);_q(c.error);z.append(c)
    return tuple(z)
