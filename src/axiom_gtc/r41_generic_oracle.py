"""Coherent generic full-weight transcript oracle with P,Q embedded in data.

Promise: n is even, full weight n/2, every Laurent quotient has degree 1.
For degenerate or shorter spectra use general classical transcript route;
no claim of a coherent fallback here. All gates exact; no measurements.
"""
from functools import lru_cache
from collections import Counter
from .r41_inplace_field import _product,_linear,_scale,inverse_scratch,_inverse
from .r41_series_gates import scaled_reciprocal_gates,scaled_gate_width,scaled_counts
from .omega_tower_field import linear_ops,linear_xor,mul
from .r41_series_transcript import Field

def _word(d,i):return tuple(range(d*i,d*(i+1)))
def _square(d,q):return tuple(_linear(linear_ops([mul(1<<i,1<<i,d) for i in range(d)],q)))
def _constant(d,q,x):return tuple(_linear(linear_ops([mul(1<<i,x,d) for i in range(d)],q)))
def _constxor(d,c,t,x):return tuple(_linear(linear_xor([mul(1<<i,x,d) for i in range(d)],c,t)))

def _layout(n,d):
    base=n*d;p=_word(d,n-2);q=_word(d,n-1);w=tuple(range(base,base+d))
    sc=tuple(range(base+d,base+2*d+inverse_scratch(d)))
    flag=base+2*d+inverse_scratch(d)
    zero_helpers=tuple(range(flag+1,flag+1+max(0,d-2)));control_helper=flag+1+max(0,d-2)
    return p,q,w,sc,flag,zero_helpers,control_helper,control_helper+1

def _root_compute(n,d,x):
    p,q,w,sc,*_= _layout(n,d)
    # Last quotient block: stored c,a -> P=c², Q=c*x+a.
    yield from _constxor(d,p,q,x)
    temp=sc[:d]
    for i,j in zip(p,temp):yield 'CX',(i,j)
    sq=_square(d,temp);yield from sq
    yield from _product(d,p,temp,w) # W=c³
    yield from sq[::-1]
    for i,j in zip(p,temp):yield 'CX',(i,j)
    yield from _square(d,p)
    for k in range(n-4,-1,-2):
        c,a=_word(d,k),_word(d,k+1)
        # W_new=c²*(W+c Q²)
        sq=_square(d,q);yield from sq;yield from _product(d,c,q,w);yield from sq[::-1]
        # Q_new=P+(cx+a)Q, before overwriting Q
        shift=_constant(d,c,x);yield from shift;yield from _product(d,c,q,p);yield from shift[::-1]
        yield from _product(d,a,q,p)
        sqc=_square(d,c);yield from sqc
        yield from _scale(d,w,c,sc);yield from _scale(d,q,c,sc)
        yield from sqc[::-1]
        for i,j in zip(p,q):yield 'SWAP',(i,j)

def _zero_toggle(q,flag,helpers):
    for i in q:yield 'X',(i,)
    if len(q)==1:yield 'CX',(q[0],flag)
    elif len(q)==2:yield 'CCX',(q[0],q[1],flag)
    else:
        chain=[('CCX',(q[0],q[1],helpers[0]))]
        for i in range(2,len(q)-1):chain.append(('CCX',(helpers[i-2],q[i],helpers[i-1])))
        yield from chain;yield 'CCX',(helpers[len(q)-3],q[-1],flag);yield from chain[::-1]
    for i in q:yield 'X',(i,)

def _controlled(g,flag,h):
    op,q=g
    if op=='X':yield 'CX',(flag,q[0])
    elif op=='CX':yield 'CCX',(flag,*q)
    elif op=='CCX':
        a,b,t=q;yield 'CCX',(flag,a,h);yield 'CCX',(h,b,t);yield 'CCX',(flag,a,h)
    elif op=='SWAP':
        a,b=q;yield 'CX',(b,a);yield 'CCX',(flag,a,b);yield 'CX',(b,a)
    else:raise ValueError(op)

def _root_mark(n,d,x,mask):
    p,q,w,sc,flag,helpers,h,_=_layout(n,d)
    z=tuple(_zero_toggle(q,flag,helpers));yield from z
    # Conditional error amplitude P²/(W*x). At a valid simple root W!=0.
    f=Field(d)
    amp=tuple(_square(d,p))+tuple(_inverse(d,w,sc))+tuple(_scale(d,p,w,sc))+tuple(_inverse(d,w,sc))+_constant(d,p,f.inv(x))
    for g in amp:yield from _controlled(g,flag,h)
    for i,t in enumerate(p):
        if mask>>i&1:yield 'CZ',(flag,t)
    for g in reversed(amp):yield from _controlled(g,flag,h)
    yield from z[::-1]

@lru_cache(None)
def root_circuit(n,d,x,mask):
    comp=tuple(_root_compute(n,d,x));return comp+tuple(_root_mark(n,d,x,mask))+comp[::-1]

def full_oracle(n,d,masks):
    f=Field(d)
    if n%2 or n<2 or len(masks)!=f.order:raise ValueError('generic full-weight scope')
    if n*d>128:raise ValueError('small actual emission only; use oracle_counts for large scope')
    comp=tuple(g for i in range(0,n,2) for g in scaled_reciprocal_gates(n,d,i))
    yield from comp
    for j,mask in enumerate(masks):yield from root_circuit(n,d,f.power(f.primitive,j),mask)
    yield from comp[::-1]

def simulate_signed(x,gates):
    phase=0
    for op,q in gates:
        if op=='X':x^=1<<q[0]
        elif op=='CX':c,t=q;x^=((x>>c)&1)<<t
        elif op=='CCX':a,b,t=q;x^=(((x>>a)&(x>>b))&1)<<t
        elif op=='SWAP':a,b=q;x^=(((x>>a)^(x>>b))&1)*((1<<a)|(1<<b))
        elif op=='CZ':a,b=q;phase^=((x>>a)&(x>>b))&1
        else:raise ValueError(op)
    return x,phase

def oracle_width(n,d):return max(scaled_gate_width(n,d),_layout(n,d)[-1])

def oracle_counts(n,d,masks):
    """Streaming exact count; root constants linear maps depend on x."""
    from .r41_series_gates import fixed_generic_counts
    c=Counter(fixed_generic_counts(n,d)['compute_uncompute_gates']);f=Field(d)
    # In the controlled amplitude only the constant x^-1 linear map
    # varies. Each controlled CX or SWAP contributes one CCX and appears
    # twice (compute and inverse). All other CCX counts independent of x.
    p,q,w,sc,*_=_layout(n,d);one=2*sum(o=='CCX' for o,qs in _root_compute(n,d,1))+sum(o=='CCX' for o,qs in _root_mark(n,d,1,0))
    base=one-2*len(_constant(d,p,1))
    correction=sum(2*len(_constant(d,p,f.inv(f.power(f.primitive,j)))) for j in range(f.order))
    return dict(width=oracle_width(n,d),transcript_compute_uncompute_CCX=c['CCX'],
                root_fixed_CCX_per_element=base,root_controlled_constant_CCX=correction,
                total_CCX_exact=c['CCX']+f.order*base+correction,
                scope='generic full-weight d=1 coherent oracle; no complete KMB emitted')
