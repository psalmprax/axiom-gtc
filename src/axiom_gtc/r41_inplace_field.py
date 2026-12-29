"""Coherent recursive in-place inversion via norm self-uncompute."""
from functools import lru_cache
from collections import Counter
from .omega_tower_field import tower,mul,tensor,linear_ops,linear_xor,term_xor

BASE3=(('CCX',(0,2,1)),('CX',(2,0)),('CX',(1,2)),('CCX',(1,2,0)),('CCX',(0,2,1)))

def inverse_scratch(d):
    if d==3:return 0
    if d not in (6,12):raise ValueError('degree')
    return d+inverse_scratch(d//2)

def _product(d,a,b,t):
    for x,y,z in tensor(d):
        for op,q,_,__ in term_xor(x,y,z,a,b,t):yield op,q

def _linear(ops):
    for op,q,b,h in ops:
        if b is not None or h is not None:raise ArithmeticError('not coherent')
        yield op,q

def _norm(k,u,v,t,delta):
    yield from _product(k,u,v,t)
    squares=[mul(1<<j,1<<j,k) for j in range(k)]
    yield from _linear(linear_xor(squares,u,t))
    yield from _linear(linear_xor([mul(delta,x,k) for x in squares],v,t))

def _scale(d,x,b,scratch):
    """x ← x*b, restore b/work, with b!=0 or x=0 guaranteed."""
    w=tuple(scratch[:d]);rest=tuple(scratch[d:])
    yield from _product(d,x,b,w)
    for a,c in zip(x,w):yield 'SWAP',(a,c)
    yield from _inverse(d,b,rest)
    yield from _product(d,x,b,w)
    yield from _inverse(d,b,rest)

def _inverse(d,x,scratch):
    if d==3:
        for op,q in BASE3:yield op,tuple(x[i] for i in q)
        return
    k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
    if delta>>k:raise ArithmeticError('norm constant')
    yield from _linear(linear_ops([reverse[1<<i] for i in range(d)],x))
    u,v=x[:k],x[k:];j=tuple(scratch[:k]);rest=tuple(scratch[k:])
    yield from _norm(k,u,v,j,delta)
    yield from _inverse(k,j,rest)
    yield from _scale(k,u,j,rest)
    yield from _scale(k,v,j,rest)
    for q,p in zip(v,u):yield 'CX',(q,p)
    # N(output)=N(input)^-1 even at zero; self-uncompute the norm.
    yield from _norm(k,u,v,j,delta)
    yield from _linear(linear_ops(B,x))

@lru_cache(None)
def inverse_gates(d):
    s=inverse_scratch(d);return tuple(_inverse(d,tuple(range(d)),tuple(range(d,d+s))))

@lru_cache(None)
def scale_gates(d,divide=False):
    if d not in (3,6,12):raise ValueError('degree')
    a=tuple(range(d));b=tuple(range(d,2*d));scratch=tuple(range(2*d,3*d+inverse_scratch(d)))
    if divide:return tuple(_inverse(d,b,scratch))+tuple(_scale(d,a,b,scratch))+tuple(_inverse(d,b,scratch))
    return tuple(_scale(d,a,b,scratch))
