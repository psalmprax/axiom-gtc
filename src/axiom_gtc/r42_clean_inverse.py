"""Clean out-of-place inverse using the norm of the result to erase the norm.

Map (x,0,0) -> (x,inv(x),0).  In quadratic-tower coordinates
N(inv(x))=inv(N(x)), including zero under inv(0)=0. Thus the inverted
norm can be erased directly from the output, rather than storing garbage
until later. The clean scratch can be reused as a whole field word.
"""
from functools import lru_cache
from collections import Counter
from .r41_inplace_field import _norm,_inverse,_linear,_product,inverse_scratch
from .omega_tower_field import tower,mul,linear_ops
from .r41_series_gates import _word
from .r42_packed_bank import _mul,_swap

def clean_inverse_scratch(d):
    if d==3:return 0
    return d//2+inverse_scratch(d//2)

def clean_inverse(d,x,y,scratch):
    if d==3:
        # x->y using direct inverse ANF, x unchanged.
        from .r41_series_gates import inverse_compute,_map
        _,ops=inverse_compute(d);yield from _map(ops,tuple(x)+tuple(y));return
    k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
    if delta>>k:raise ArithmeticError('norm constant')
    yield from _linear(linear_ops([reverse[1<<i] for i in range(d)],x))
    u,v=x[:k],x[k:];a,b=y[:k],y[k:];N=tuple(scratch[:k]);rest=tuple(scratch[k:])
    yield from _norm(k,u,v,N,delta)
    yield from _inverse(k,N,rest)
    for i,j in zip(v,u):yield 'CX',(i,j)
    yield from _product(k,u,N,a)
    yield from _product(k,v,N,b)
    for i,j in zip(v,u):yield 'CX',(i,j)
    # a,b represent inverse in same tower basis, including x=0.
    yield from _norm(k,a,b,N,delta)
    yield from _linear(linear_ops(B,x));yield from _linear(linear_ops(B,y))

@lru_cache(None)
def clean_inverse_gates(d):
    return tuple(clean_inverse(d,_word(d,0),_word(d,1),tuple(range(2*d,2*d+clean_inverse_scratch(d)))))

def compact_width(n,d):
    return n*d+d+max(d,clean_inverse_scratch(d))

def compact_scaled_reciprocal(n,d,start):
    x=_word(d,start);base=n*d;ci=tuple(range(base,base+d));temp=tuple(range(base+d,base+2*d))
    inv=tuple(clean_inverse(d,x,ci,tuple(range(base+d,base+d+clean_inverse_scratch(d)))))
    yield from inv
    for k in range(1,n-start):
        b=_word(d,start+k)
        yield from _mul(b,ci,temp,d)
        for j in range(2*k+1,n-start):yield from _mul(temp,_word(d,start+j-k),_word(d,start+j),d)
        yield from _mul(b,ci,temp,d)
    for k in range(n-start-1,0,-1):
        b=_word(d,start+k)
        yield from _mul(b,ci,temp,d)
        for j in range(2*k,n-start):yield from _mul(temp,_word(d,start+j-k),_word(d,start+j),d)
        yield from _mul(b,ci,temp,d)
    yield from inv[::-1]

def compact_packed_gates(n,d,degrees=(),*,ops=None):
    from .r42_packed_bank import plan,_xor
    base=n*d;ci=tuple(range(base,base+d));temp=tuple(range(base+d,base+2*d));word=lambda i:_word(d,i)
    inv=None
    for op,*q in (plan(tuple(degrees)) if ops is None else ops):
        if op=='BEGIN':
            inv=tuple(clean_inverse(d,word(q[0]),ci,tuple(range(base+d,base+d+clean_inverse_scratch(d)))))
            yield from inv
        elif op=='END':yield from inv[::-1]
        elif op in ('DIV','SCALE'):
            i,c=q;a=word(i);c=word(c);b,e=(ci,c) if op=='DIV' else (c,ci)
            yield from _mul(a,b,temp,d);yield from _swap(a,temp);yield from _mul(a,e,temp,d)
        elif op=='MUL_XOR':i,j,t=q;yield from _mul(word(i),word(j),word(t),d)
        elif op=='XOR':i,j=q;yield from _xor(word(i),word(j))
        elif op=='SWAP':i,j=q;yield from _swap(word(i),word(j))
        else:raise ValueError(op)

def compact_counts(n,d,degrees):
    from .r42_packed_bank import packed_counts
    from .r41_series_gates import fixed_generic_counts,scaled_counts,inverse_compute
    # Substitute clean inverse compute/uncompute schedule at each invocation.
    inv=Counter(o for o,q in clean_inverse_gates(d));old=Counter(o for o,*q in inverse_compute(d)[1])
    delta={o:inv[o]-old[o] for o in set(inv)|set(old)}
    packed=Counter(packed_counts(n,d,degrees))
    packed.update({o:2*len(degrees)*v for o,v in delta.items()})
    m=0;transcript=Counter()
    for k in degrees:
        transcript.update(scaled_counts(n,d,m+k-1)['gates'])
        m+=2*k
    transcript.update({o:2*len(degrees)*v for o,v in delta.items()})
    return dict(width=compact_width(n,d),packed=dict(+packed),transcript=dict(+transcript))
