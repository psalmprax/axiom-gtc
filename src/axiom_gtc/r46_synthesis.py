"""Reversible generic polynomial synthesis from R45 projective heads.

Uses the carry's low GF4096 component as the final polynomial scale;
zero scale and zero local remainders are excluded by explicit promises.
The 24-bit extraction carry is restored by inverse synthesis. No new default.
"""
from functools import lru_cache
from .r45_projective import (F, MASK, Emitter, kappa, pevalK, alpha, trim, pmul,
    padd, pdiv, synthesize, prod, deferred, inverse_measured, phase_prod,
    scaleK_fast, lin, lx, xor, ftensor, _linear, phase_inverse)
from .omega_tower_field import term_xor
from .omega_actual_tower import interp
from .r46_projected_tensor import projected_product84


def bank(start,n=12):return tuple(range(start,start+n))
def flat(words):return tuple(q for w in words for q in w)
def scale12_pair(builder,a,p,scratch,divide=False):
    tmp=tuple(scratch[:12]); work=tuple(scratch[12:24])
    if divide:yield from inverse_measured(builder,12,a,scratch[:12])
    masks=[]
    for w in p:masks.append((yield from deferred(builder,12,w,a,tmp)))
    yield from inverse_measured(builder,12,a,work)
    for w,m in zip(p,masks):yield from phase_prod(12,w,a,m)
    if not divide:yield from inverse_measured(builder,12,a,work)


def scale12_pair_fast(builder,a,p,scratch,divide=False):
    # Keep a unchanged; compute inverse on a temporary copy and HMR it
    # with a recursive phase debt, avoiding an extra complete inversion.
    inv=tuple(scratch[:12]);tmp=tuple(scratch[12:24]);masks=[]
    if not divide:
        for w in p:masks.append((yield from deferred(builder,12,w,a,tmp)))
    yield from xor(a,inv);yield from inverse_measured(builder,12,inv,tmp)
    if divide:
        for w in p:masks.append((yield from deferred(builder,12,w,inv,tmp)))
    for w,m in zip(p,masks):yield from phase_prod(12,w,a if divide else inv,m)
    debt,g=builder.hmr(inv);yield from g
    # phase_inverse needs only the already clean 12-bit buffer.
    yield from phase_inverse(builder,12,a,debt,tmp)


def divide_q(words,i,reverse=False):
    """In-place monic q_i division, [r0,r1,Q...] from coefficients."""
    cols=[F.mul(kappa(i),1<<j) for j in range(12)]
    js=range(2,len(words)) if reverse else range(len(words)-1,1,-1)
    for j in js:
        yield from xor(words[j],words[j-1]);yield from lx(cols,words[j],words[j-2])


def alpha_chart(words,i):
    yield from lx([F.mul(2*i,1<<j) for j in range(12)],words[1],words[0])


@lru_cache(None)
def quotient_tensor(k):
    """Multiply degree-one P by k-1 coefficient Q, into k coefficients."""
    if k==1:return ()
    pts=tuple(range(k));I=interp([[F.power(x,j) for j in range(k)] for x in pts],4179)
    out=[]
    for j,x in enumerate(pts):
        P=[1<<i for i in range(12)]+[F.mul(x,1<<i) for i in range(12)]
        Q=[F.mul(F.power(x,j),1<<i) for j in range(k-1) for i in range(12)]
        L=[I[t][j] for t in range(k)]
        for a,b,c in ftensor(12):
            u=sum(((a&v).bit_count()&1)<<i for i,v in enumerate(P))
            v=sum(((b&w).bit_count()&1)<<i for i,w in enumerate(Q))
            z=sum(F.mul(c,w)<<(12*t) for t,w in enumerate(L))
            out.append((u,v,z))
    return tuple(out)


def add_quotient(P,D,N):
    k=len(N);Q=D[2:]
    for u,v,z in quotient_tensor(k):
        for o,q in _linear(term_xor(u,v,z,flat(P),flat(Q),flat(N))):yield o,q,()
    # P*R has degree 2; div by monic quadratic has scalar p1*r1.
    yield from prod(12,P[1],D[1],N[0])


@lru_cache(None)
def quotient_projected_tensor(k,i):
    """Interpolate P(x)D(x)/q_i(x) at k distinct base-field points.
    Addition of the separately available new remainder/q_i completes
    quotient(PD/q_i) exactly; both interpolation contributions are linear.
    """
    pts=tuple(range(k));I=interp([[F.power(x,j) for j in range(k)] for x in pts],4179)
    out=[];remcols=[0]*24
    for j,x in enumerate(pts):
        P=[1<<l for l in range(12)]+[F.mul(x,1<<l) for l in range(12)]
        D=[F.mul(F.power(x,t),1<<l) for t in range(k+1) for l in range(12)]
        qi=F.mul(x,x)^x^kappa(i);inv=F.inv(qi)
        L=[F.mul(I[t][j],inv) for t in range(k)]
        for l,v in enumerate(P):remcols[l]^=sum(F.mul(v,w)<<(12*t) for t,w in enumerate(L))
        for a,b,c in ftensor(12):
            u=sum(((a&v).bit_count()&1)<<l for l,v in enumerate(P))
            v=sum(((b&w).bit_count()&1)<<l for l,w in enumerate(D))
            z=sum(F.mul(c,w)<<(12*t) for t,w in enumerate(L))
            out.append((u,v,z))
    return tuple(out),tuple(remcols)


def add_projected_part(P,D,N,i):
    for u,v,z in quotient_projected_tensor(len(N),i)[0]:
        for o,q in _linear(term_xor(u,v,z,flat(P),flat(D),flat(N))):yield o,q,()


def add_remainder_part(P,N,i):
    yield from lx(quotient_projected_tensor(len(N),i)[1],flat(P),flat(N))


def layout(m):
    heads=[(bank(24*i),bank(24*i+12)) for i in range(m)]
    N=[bank(24*m)];D=list(heads[-1]);stages=[]
    for i in range(m-2,-1,-1):
        P=heads[i];stages.append((i,P,tuple(N),tuple(D)))
        N,D=D,list(P)+N
    return tuple(N),tuple(D),tuple(stages)


def synth_gates(m,builder,reverse=False,optimized=False,debt=None,recursive_credit=False):
    if not 1<=m<=35:raise ValueError('head count')
    _,_,stages=layout(m);scratch=bank(24*m+24,25);a=bank(24*m);last=(bank(24*(m-1)),bank(24*(m-1)+12))
    base_scale=scale12_pair_fast if optimized else scale12_pair
    if recursive_credit and (debt is None or not optimized):raise ValueError("recursive credit needs paired optimized synthesis")
    if recursive_credit:
        from .r48_phase_credit import divide_exact
    if debt is not None and not optimized:raise ValueError("debt route requires optimized synthesis")
    if reverse and debt is not None and debt and max(b for row in debt.values() for b in row)>=builder.cbit:
        raise ValueError("reverse emitter classical IDs must follow forward debt")
    if not reverse:
        yield from alpha_chart(last,m-1)
        if debt is None:yield from base_scale(builder,a,last,scratch)
        else:
            if debt:raise ValueError("forward debt must be empty")
            ds=[]
            for w in last:ds.extend((yield from deferred(builder,12,w,a,scratch[:12])))
            debt[m-1]=tuple(ds)
        for i,P,N,D in stages:
            yield from alpha_chart(P,i)
            if optimized:yield from add_projected_part(P,D,N,i)
            yield from divide_q(D,i)
            if not optimized:yield from add_quotient(P,D,N)
            yield from alpha_chart(P,i);yield from alpha_chart(D[:2],i)
            if debt is None:yield from scaleK_fast(builder,flat(P),flat(D[:2]),scratch,projector=projected_product84)
            else:debt[i]=yield from deferred(builder,24,flat(P),flat(D[:2]),scratch[:24])
            yield from alpha_chart(P,i);yield from alpha_chart(D[:2],i)
            if optimized:yield from add_remainder_part(P,N,i)
            yield from divide_q(D,i,True);yield from divide_q(P+N,i,True)
    else:
        if debt is not None and set(debt)!=set(range(m)):raise ValueError("incomplete synthesis debt")
        for i,P,N,D in reversed(stages):
            yield from divide_q(P+N,i)
            if optimized:yield from add_remainder_part(P,N,i)
            yield from divide_q(D,i)
            yield from alpha_chart(P,i);yield from alpha_chart(D[:2],i)
            if recursive_credit:yield from divide_exact(builder,flat(P),flat(D[:2]),scratch)
            else:yield from scaleK_fast(builder,flat(P),flat(D[:2]),scratch,True,projector=projected_product84)
            if debt is not None:
                for q,b in zip(flat(P),debt.pop(i)):yield "PZ",(q,),(b,)
            yield from alpha_chart(P,i);yield from alpha_chart(D[:2],i)
            if not optimized:yield from add_quotient(P,D,N)
            yield from divide_q(D,i,True)
            if optimized:yield from add_projected_part(P,D,N,i)
            yield from alpha_chart(P,i)
        yield from base_scale(builder,a,last,scratch,True)
        if debt is not None:
            for q,b in zip(flat(last),debt.pop(m-1)):yield "PZ",(q,),(b,)
        yield from alpha_chart(last,m-1)


def promised_reference(heads,carry):
    """Independent word-level check of all promised pivots and scale."""
    a=carry&MASK
    if not a:raise ValueError('zero carry scale')
    m=len(heads);h=heads[-1];N=[a];D=[F.mul(a,(h&MASK)^F.mul(2*(m-1),h>>12)),F.mul(a,h>>12)]
    for i in range(m-2,-1,-1):
        if not pevalK(D,alpha(i)):raise ValueError('zero synthesis remainder')
        h=heads[i];P=[(h&MASK)^F.mul(2*i,h>>12),h>>12]
        W=padd(pmul([kappa(i),1,1],N),pmul(P,D))
        N,D=D,W
    n,d=synthesize(heads,[False]*m)
    assert trim(N)==[F.mul(a,x) for x in n] and trim(D)==[F.mul(a,x) for x in d]
    return N,D
