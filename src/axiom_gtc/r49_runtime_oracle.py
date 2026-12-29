"""Opt-in runtime-mask dual root phase for R43's clean padded bank.
No normalized coefficient bank required: invert derivative per nonzero root.
All inputs and degree metadata restored; no computational-basis measurement.
"""
from functools import lru_cache
from .r41_series_gates import _word,_map,inverse_compute
from .r43_bidirectional_bank import layout
from .r46_zerochart import measured_selector
from .omega_tower_field import mul
from .r39plus_runtime_root import lift

@lru_cache(None)
def dual_controls(d):
    return tuple(tuple(mul(1<<j,1<<i,d) for j in range(d)) for i in range(d))

def dual_root_phase(n,d,t,builder,mask):
    """Replace rank42 contraction by d classically-controlled parity rows.
    L_i(P) = sum_j P_j <mask, e_i*e_j>; compute L once in a clean helper.
    Mark L_i * inverse(D)_i * root using one AND and CZ, then repay
    HMR on the AND and undo the linear runtime parity. Keep field inverse
    scaffold untouched. Uses R43's separate clean routing helper.
    """
    base=n*d;w,invops=inverse_compute(d);aux=tuple(range(base,base+w-d));flag=base+w-d;h=flag+1
    L=layout(n,d)[-2];p=_word(d,0);q=_word(d,t);D=_word(d,t+1)
    if t<2 or len(mask)!=d or L in aux+(flag,h):raise ValueError('root layout')
    yield from measured_selector(q,flag,aux[:max(0,d-2)],builder)
    y=aux[:d];mapping=D+aux;yield from lift(_map(invops,mapping))
    for i,form in enumerate(dual_controls(d)):
        rows=tuple(('PCX',(x,L),tuple(mask[k] for k in range(d) if v>>k&1)) for x,v in zip(p,form) if v)
        yield from rows
        yield 'CCX',(flag,y[i],h),()
        yield 'CZ',(h,L),()
        debt,g=builder.hmr((h,));yield from g
        yield 'PCZ',(flag,y[i]),debt
        yield from reversed(rows)
    yield from lift(_map(invops[::-1],mapping))
    yield from measured_selector(q,flag,aux[:max(0,d-2)],builder,True)
