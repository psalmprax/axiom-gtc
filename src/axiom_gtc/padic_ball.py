"""Bounded Q_p balls: (p, v, N, u) denotes p**v*u + p**N Z_p.

Nonzero balls have v<N and a canonical unit 0<u<p**(N-v).
A ball containing zero is canonical (p,N,N,0), not exact zero.
No provenance or correlated-error tracking; operands are independent balls.
"""
from fractions import Fraction
from .bounds import exact, MAX_BITS
from .core import _prime

BALL_OPS = ('add','sub','mul','inv','div')
EXP_LIMIT = MAX_BITS-1


def _exp(n):
    if type(n) is not int:
        raise TypeError('integer exponent required')
    if not -EXP_LIMIT <= n <= EXP_LIMIT:
        raise ValueError('p-adic exponent budget exceeded')
    return n


def _p_arg(p):
    if type(p) is not int: raise TypeError('integer prime required')
    if not 2 <= p <= 2**31-1: raise ValueError('invalid prime range')
    return p


def _mod(p,k):
    if not 0 <= k <= EXP_LIMIT or (p.bit_length()-1)*k >= MAX_BITS:
        raise ValueError('p-adic modulus bit budget exceeded')
    m=p**k
    if m.bit_length()>MAX_BITS: raise ValueError('p-adic modulus bit budget exceeded')
    return m


def _ball_args(a):
    if type(a) not in (tuple,list) or len(a)!=4:
        raise TypeError('expected (prime, valuation, precision, unit)')
    p,v,n,u=a
    _p_arg(p); _exp(v); _exp(n)
    if type(u) is not int: raise TypeError('integer unit required')
    exact(u)
    if v>n or u<0: raise ValueError('invalid ball')
    return p,v,n,u


def _validate(a):
    p,v,n,u=_ball_args(a)
    if v==n:
        if u!=0: raise ValueError('noncanonical zero ball')
    elif not 0<u<_mod(p,n-v) or u%p==0:
        raise ValueError('noncanonical unit')
    return p,v,n,u


def _normalize(p,v,n,u):
    _exp(v); _exp(n)
    if v>=n: return p,n,n,0
    u%= _mod(p,n-v)
    if not u: return p,n,n,0
    while u%p==0:
        u//=p; v+=1
    return p,v,n,u


def padic_ball(x,p,precision):
    """Enclose exact rational x at signed absolute precision N."""
    _prime(p); n=_exp(precision); x=Fraction(exact(x))
    if not x: return p,n,n,0
    a,b=x.numerator,x.denominator
    v=0
    while a%p==0: a//=p; v+=1
    while b%p==0: b//=p; v-=1
    if v>=n: return p,n,n,0
    _exp(v); m=_mod(p,n-v)
    return p,v,n,a*pow(b,-1,m)%m


def _op_args(a,operation,b):
    a=_ball_args(a)
    if type(operation) is not str or operation not in BALL_OPS:
        raise ValueError('unsupported ball operation')
    if (b is None)!=(operation=='inv'): raise ValueError('invalid operand count')
    if b is not None:
        b=_ball_args(b)
        if a[0]!=b[0]: raise ValueError('mixed prime domains')
    return a,b


def padic_ball_op(a,operation,b=None):
    """Exact image balls for independent operands; division requires a nonzero ball."""
    a,b=_op_args(a,operation,b)
    p,v,n,u=_validate(a); _prime(p)
    if operation=='inv':
        if not u: raise ValueError('ball contains zero')
        return _normalize(p,-v,n-2*v,pow(u,-1,_mod(p,n-v)))
    _,w,m,t=_validate(b)
    if operation in ('add','sub'):
        N=min(n,m); V=min(v,w,N)
        if V==N: return p,N,N,0
        modulus=_mod(p,N-V)
        A=0 if v>=N else u*p**(v-V)%modulus
        B=0 if w>=N else t*p**(w-V)%modulus
        return _normalize(p,V,N,A+B if operation=='add' else A-B)
    if operation=='mul':
        N=min(n+w,m+v); V=v+w
        return _normalize(p,V,N,u*t)
    if not t: raise ValueError('divisor ball contains zero')
    V=v-w; N=min(n-w,m+v-2*w)
    if not u: return _normalize(p,V,N,0)
    modulus=_mod(p,N-V)
    return _normalize(p,V,N,u*pow(t,-1,modulus))
