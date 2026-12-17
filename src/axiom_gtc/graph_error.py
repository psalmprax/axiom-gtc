"""Exact rational infinity-norm error certificates for affine/ReLU DAGs.

Bounds concern mathematical arithmetic, not floating-point rounding.
Each affine node supplies original and approximate weight/bias arrays.
"""
from fractions import Fraction as Q
from dataclasses import dataclass
def q(x):
    if type(x) not in (int,Q) or max(Q(x).numerator.bit_length(),Q(x).denominator.bit_length())>128:raise ValueError('coefficient budget')
    return Q(x)
def matrix(w):
    if type(w) is not tuple or not 1<=len(w)<=128 or any(type(r) is not tuple or not 1<=len(r)<=128 or len(r)!=len(w[0]) for r in w):raise ValueError('matrix shape')
    return tuple(tuple(q(x) for x in r) for r in w)
def norm(w):return max(sum(map(abs,r)) for r in w)
@dataclass(frozen=True)
class Bound:
    magnitude:Q
    error:Q
def propagate(input_bound,nodes):
    m=q(input_bound)
    if m<0 or type(nodes) is not tuple or len(nodes)>128:raise ValueError('graph budget')
    v=[Bound(m,Q(0))]
    for node in nodes:
        op,a,b=node
        if type(a) is not int or not 0<=a<len(v):raise ValueError('dependency')
        z=v[a]
        if op=='affine':
            w,t,c,d=b;w,t=matrix(w),matrix(t);c,d=tuple(map(q,c)),tuple(map(q,d))
            if len(w)!=len(t) or len(w[0])!=len(t[0]) or len(c)!=len(w) or len(d)!=len(w):raise ValueError('affine shape')
            delta=norm(tuple(tuple(x-y for x,y in zip(r,s)) for r,s in zip(w,t)))
            z=Bound(norm(w)*z.magnitude+max(map(abs,c)),norm(t)*z.error+delta*z.magnitude+max(abs(x-y) for x,y in zip(c,d)))
        elif op=='relu' and b is None:pass
        elif op=='add' and type(b) is int and 0<=b<len(v):z=Bound(z.magnitude+v[b].magnitude,z.error+v[b].error)
        else:raise ValueError('unsupported error rule')
        if max(z.magnitude.numerator.bit_length(),z.magnitude.denominator.bit_length(),z.error.numerator.bit_length(),z.error.denominator.bit_length())>4096:raise ValueError('bound growth')
        v.append(z)
    return tuple(v)
def verify(input_bound,nodes,certificate):
    try:return type(certificate) is tuple and certificate==propagate(input_bound,nodes)
    except (ValueError,TypeError,IndexError):return False
