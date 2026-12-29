"""Optional runtime-mask phase stage on the R43 padded rational bank.

Every rank term computes a quantum AND, applies its runtime-classical-mask
parity conditioned on the root flag, then X-measures/resets that helper
and repays its exact phase. No computational-basis syndrome measurement.
This is a research gate IR; no change to default decoder or KMB artifact.
Requires the complete R43 packed rational bank and nonzero-root domain.
"""
from .r42_packed_bank import _chart,_advance,_zero_toggle,_word,_map,inverse_compute
from .omega_tower_field import tensor,frame
from .r41_inplace_field import _linear
from .r41_series_transcript import Field

def lift(g):
    return ((o,q,()) for o,q in g)

def phase(n,d,t,builder,mask):
    """Preserve P,Q and inverse x Q', phase by runtime mask parity at root."""
    base=n*d;w,invops=inverse_compute(d);aux=tuple(range(base,base+w-d));flag=base+w-d;h=flag+1
    p=_word(d,0);q=_word(d,t);D=_word(d,t+1)
    if t<2:raise ValueError("fixed padded degree >=2")
    z=tuple(_zero_toggle(q,flag,aux[:max(0,d-2)]));yield from lift(z)
    y=aux[:d];mapping=D+aux
    yield from lift(_map(invops,mapping))
    for u,v,c in tensor(d):
        a,A=frame(u,p);b,B=frame(v,y)
        G=tuple(_linear(A+B))
        yield from lift(G)
        yield 'CCX',(a,b,h),()
        yield 'PCZ',(flag,h),tuple(mask[j] for j in range(d) if c>>j&1)
        debt,g=builder.hmr((h,));yield from g
        yield 'PCZ',(a,b),debt
        yield from lift(G[::-1])
    yield from lift(_map(invops[::-1],mapping))
    yield from lift(z[::-1])

def scan(n,d,builder,locations=None,independent_points=False):
    f=Field(d);t=n//2
    sites=range(f.order) if locations is None else locations
    advance=tuple(_advance(n,d,t))
    for j in sites:
        x=f.anti[j];chart=tuple(_chart(n,d,t,x,not independent_points))
        yield from lift(chart)
        yield from phase(n,d,t,builder,tuple(range(d*j,d*(j+1))))
        yield from lift(chart[::-1])
        if not independent_points:yield from lift(advance)
