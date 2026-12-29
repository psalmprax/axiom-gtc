"""Paired extraction with delayed phase settlement on restored multiplicands.

A forward X-measure/reset of an old multiplication input contributes a
classically known parity sign on that old value. For a compute-diagonal-
uncompute composition the sign commutes with the diagonal marker, and can
be settled when the inverse recreates exactly that old word. The forward
half alone is *not* an exact zero-phase gate. Only the paired generator
(with its debt ledger and a diagonal middle operation) is admitted here.
"""
from .r45_projective import F,chart_gates,scaleK_fast,deferred,swap,lx,prod,constant,kappa
from .r46_projected_tensor import projected_product84
from .r47_division_credit import divide_value,multiply_exact_credit


def paired_extraction(m,builder,mark=(),with_chart=True,division_credit=False,credit_route=None):
    """Generic nonzero-pivot R46 extraction, diagonal mark, exact inverse.

    `mark` must be a fixed sequence of diagonal phase gates on quantum data
    or classical parity conditioned phase gates; no measurement/writes.
    Materialize and validate it before emitting any operations. We do not
    permit arbitrary mark code to manipulate the builder's mask IDs.
    """
    if type(m) is not int or not 1<=m<=35:raise ValueError('degree')
    base=24*m;carry=tuple(range(base,base+24));scratch=tuple(range(base+24,base+49));width=base+49
    mark=tuple(mark);allowed={'CZ':2,'PZ':1,'PCZ':2,'PCZB':2}
    for o,q,c in mark:
        if o not in allowed or len(q)!=allowed[o] or len(set(q))!=len(q) or any(type(w) is not int or not 0<=w<base+24 for w in q):raise ValueError('non-diagonal or out-of-bank marker')
        if o=='CZ' and c:raise ValueError('unexpected marker control')
        if o in ('PZ','PCZ') and any(type(x) is not int or not 0<=x<builder.cbit for x in c):raise ValueError('marker refers to future/non-input bit')
        if o=='PCZB' and any(len(pair)!=2 or any(type(x) is not int or not 0<=x<builder.cbit for x in pair) for pair in c):raise ValueError('marker refers to future/non-input bit')
    yield from _paired_core(m,builder,lambda: iter(mark),with_chart,division_credit,credit_route)

def _paired_core(m,builder,middle,with_chart,division_credit,credit_route=None):
    """Internal, caller must prove middle is exact diagonal on heads/carry."""
    base=24*m;carry=tuple(range(base,base+24));scratch=tuple(range(base+24,base+49))
    if credit_route is not None and not division_credit:raise ValueError("credit route requires paired division")
    fdiv,rmul,rdiv=(divide_value,multiply_exact_credit,None) if credit_route is None else credit_route
    ledger=[];divledger=[]
    if with_chart:yield from chart_gates(m)
    yield 'X',(carry[0],),()
    for i in range(m):
        slot=tuple(range(24*i,24*(i+1)));n=slot;d=carry
        if i:
            mask=yield from deferred(builder,24,n,d,scratch[:24]);ledger.append((i,n,mask))
        for j in range(i):
            head=tuple(range(24*j,24*(j+1)));c=2*(i^j);cols=[F.mul(c,1<<b) for b in range(12)]
            yield from lx(cols,head[12:],head[:12]);yield from prod(24,head,n,d);yield from lx(cols,head[12:],head[:12])
            k=F.inv(kappa(i)^kappa(j));yield from constant(12,k,d[:12]);yield from constant(12,k,d[12:]);n,d=d,n
        if division_credit:
            credit=yield from fdiv(builder,d,n,scratch);divledger.append((i,d,n,credit))
        else:yield from scaleK_fast(builder,d,n,scratch,True,projector=projected_product84)
        if i%2==0:yield from swap(n,d)
    yield from middle()
    for i in range(m-1,-1,-1):
        slot=tuple(range(24*i,24*(i+1)));n=carry;d=slot
        if i%2==0:yield from swap(n,d);n,d=d,n
        if division_credit:
            row,da,db,credit=divledger.pop()
            if (row,da,db)!=(i,d,n):raise AssertionError("division debt order/wire mismatch")
            yield from rmul(builder,d,n,scratch,credit)
        else:yield from scaleK_fast(builder,d,n,scratch,False,projector=projected_product84)
        for j in range(i-1,-1,-1):
            n,d=d,n;k=kappa(i)^kappa(j);yield from constant(12,k,d[:12]);yield from constant(12,k,d[12:])
            head=tuple(range(24*j,24*(j+1)));cols=[F.mul(2*(i^j),1<<b) for b in range(12)]
            yield from lx(cols,head[12:],head[:12]);yield from prod(24,head,n,d);yield from lx(cols,head[12:],head[:12])
        if i:
            if rdiv is None:yield from scaleK_fast(builder,n,d,scratch,True,projector=projected_product84)
            else:yield from rdiv(builder,n,d,scratch)
            row,w,mask=ledger.pop()
            if row!=i or w!=n:raise AssertionError('debt order/wire mismatch')
            for q,c in zip(w,mask):yield 'PZ',(q,),(c,)
    if ledger or divledger:raise AssertionError('unpaid debt')
    yield 'X',(carry[0],),()
    if with_chart:yield from chart_gates(m)[::-1]
