"""Rational interval oracle for bounded nonlinear transformer primitives.

All endpoints are exact rational numbers. Series remainders are proven by
Taylor's theorem; no assumptions about platform libm accuracy. Operations
round outward to a fixed dyadic grid to limit fraction growth. This is a
reference evaluator, not a certificate for arbitrary compiled kernels.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from math import isqrt,factorial
from functools import lru_cache
GRID=1<<64
def _down(x):return F(x.numerator*GRID//x.denominator,GRID)
def _up(x):return -_down(-x)
def _q(x):
    if type(x) not in (int,F) or abs(x)>2**120:raise ValueError('rational domain')
    return F(x)
@dataclass(frozen=True)
class Interval:
    lo:F
    hi:F
    def __post_init__(self):
        if type(self.lo) is not F or type(self.hi) is not F or self.lo>self.hi or max(abs(self.lo),abs(self.hi))>2**120:raise ValueError('interval domain')
    @classmethod
    def point(cls,x):
        x=_q(x);return cls(x,x)
    def __add__(a,b):return outward(a.lo+b.lo,a.hi+b.hi)
    def __neg__(a):return Interval(-a.hi,-a.lo)
    def __sub__(a,b):return a+-b
    def __mul__(a,b):
        z=[x*y for x in (a.lo,a.hi) for y in (b.lo,b.hi)];return outward(min(z),max(z))
    def __truediv__(a,b):
        if b.lo<=0<=b.hi:raise ValueError('division interval contains zero')
        return a*outward(1/b.hi,1/b.lo)
    def square(a):
        x,y=a.lo*a.lo,a.hi*a.hi;return outward(0 if a.lo<=0<=a.hi else min(x,y),max(x,y))
    def sqrt(a):
        if a.lo<0:raise ValueError('negative sqrt interval')
        def root(x):return isqrt(x.numerator*GRID*GRID//x.denominator)
        l,h=root(a.lo),root(a.hi)
        return Interval(F(l,GRID),F(h+int(F(h*h,GRID*GRID)<a.hi),GRID))
    def binary32(a):
        """Enclose one correctly rounded finite binary32 result (RNE).
        Assumes gradual underflow. Reject possible overflow."""
        m=max(abs(a.lo),abs(a.hi));limit=F((2**24-1)*2**104)
        if m>limit:raise OverflowError('binary32 range')
        e=m/F(2**24)+F(1,2**150)
        if m+e>limit:raise OverflowError('binary32 rounding range')
        return outward(a.lo-e,a.hi+e)
def outward(lo,hi):return Interval(_down(F(lo)),_up(F(hi)))
def isum(xs):
    z=Interval.point(0)
    for x in xs:z=z+x
    return z
def exp_negative(x):
    """exp(-x), 0<=x<=64, Taylor remainder <= x^(N+1)/(N+1)!.
    For larger x use monotonicity and the certified upper endpoint at 64."""
    x=_q(x)
    if x<0:raise ValueError('negative argument')
    if x>64:return Interval(F(0),exp_negative(F(64)).hi)
    # Exact rational series, sufficiently many terms for bounded domain.
    term=F(1);total=term
    for n in range(1,385):
        term*=-x/n;total+=term
        r=abs(term*x/(n+1))
        if r<=F(1,2**72):return outward(max(F(0),total-r),min(F(1),total+r))
    raise ValueError('series budget')
@lru_cache(maxsize=1)
def pi_interval():
    def atan_inv(k):
        x=F(1,k);z=sum((-1)**i*x**(2*i+1)/(2*i+1) for i in range(40));r=x**81/81
        return outward(z,z+r)
    return Interval.point(16)*atan_inv(5)-Interval.point(4)*atan_inv(239)
def erf_positive(x):
    """Integrate Taylor expansion of exp(-t^2), bounded Lagrange remainder."""
    x=_q(x)
    if x<0:raise ValueError('erf domain')
    if x>8:return Interval(erf_positive(F(8)).lo,F(1))
    term=x;z=term
    for n in range(1,385):
        term*=-x*x/n;z+=term/(2*n+1)
        r=abs(term*x*x/((n+1)*(2*n+3)))
        if r<=F(1,2**72):
            out=(Interval.point(2)/pi_interval().sqrt())*outward(z-r,z+r)
            return Interval(max(F(0),out.lo),min(F(1),out.hi))
    raise ValueError('erf series budget')
def erf(x):
    def at(v):return erf_positive(v) if v>=0 else -erf_positive(-v)
    return Interval(at(x.lo).lo,at(x.hi).hi)
def gelu(x):
    return x*(Interval.point(1)+erf(x/Interval.point(2).sqrt()))/Interval.point(2)
def softmax(xs):
    if type(xs) is not tuple or not 1<=len(xs)<=64 or any(type(x) is not Interval for x in xs):raise ValueError('softmax domain')
    # A common exact shift ensures every exponent is nonpositive.
    m=max(x.hi for x in xs)
    e=tuple(Interval(exp_negative(m-x.lo).lo,exp_negative(m-x.hi).hi) for x in xs)
    den=isum(e)
    if den.lo<=0:raise ValueError('softmax denominator not separated')
    return tuple(x/den for x in e)
def layernorm(xs,gamma,beta,eps):
    if type(xs) is not tuple or not 1<=len(xs)<=128 or len(xs)!=len(gamma) or len(xs)!=len(beta) or type(eps) is not F or eps<=0:raise ValueError('normalization domain')
    n=Interval.point(len(xs));m=isum(xs)/n
    z=tuple(x-m for x in xs);var=isum(x.square() for x in z)/n
    den=(var+Interval.point(eps)).sqrt()
    return tuple(x/den*Interval.point(g)+Interval.point(b) for x,g,b in zip(z,gamma,beta))
