"""Measured root membership phase: 11 CCX per GF4096 location.

Requires a monic locator and an already normalized error evaluator R:
R(x)=error value at each nonzero root. The derivation/normalization of R
is a separate missing coherent decoder stage. Classical runtime masks
are not compiled into the circuit. HMR results repay each AND exactly.
"""
from collections import Counter
from .r45_projective import Emitter,lin,lx,constant,F
from .r41_series_transcript import Field
from .r41_series_gates import _word
from .omega_tower_field import mul

def root_mark(builder,q,r,mask,helpers):
    d=len(q)
    if len(helpers)<d-1:raise ValueError('root workspace')
    if d<2:raise ValueError('degree')
    for x in q:yield 'X',(x,),()
    chain=[(q[0],q[1],helpers[0])]
    for i in range(2,d):chain.append((helpers[i-2],q[i],helpers[i-1]))
    for a,b,c in chain:yield 'CCX',(a,b,c),()
    flag=chain[-1][-1]
    for j,x in enumerate(r):yield 'PCZ',(flag,x),(mask[j],)
    for a,b,c in reversed(chain):
        m,g=builder.hmr((c,));yield from g;yield 'PCZ',(a,b),m
    for x in q:yield 'X',(x,),()

def scan(m,d,builder,maskbase=0):
    """Fixed monic degree-m locator, lower m words and R m words.
    Classical mask register position j*d. Builder-generated HMR IDs must
    start above all input mask bits. Every field coefficient is restored."""
    f=Field(d);base=2*m*d;helpers=tuple(range(base,base+d-1))
    p=_word(d,0);q=_word(d,m)
    advance=[]
    for i in range(1,m):
        v=f.power(f.primitive,i)
        advance.extend(constant(d,v,_word(d,i)));advance.extend(constant(d,v,_word(d,m+i)))
    for j,x in enumerate(f.anti[:f.order]):
        chart=[]
        for i in range(1,m):
            chart.extend(('CX',(a,b),()) for a,b in zip(_word(d,i),p))
            chart.extend(('CX',(a,b),()) for a,b in zip(_word(d,m+i),q))
        v=f.power(x,m)
        chart.extend(('X',(q[i],),()) for i in range(d) if v>>i&1)
        yield from chart
        yield from root_mark(builder,q,p,tuple(range(maskbase+j*d,maskbase+(j+1)*d)),helpers)
        yield from chart[::-1]
        yield from advance

def count(d):return ((1<<d)-1)*(d-1)
