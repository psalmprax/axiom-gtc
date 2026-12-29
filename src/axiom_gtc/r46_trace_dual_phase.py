"""Opt-in trace-dual residue phase bypass for structured runtime masks.

For monic squarefree degree-m D, all roots in F*, and deg(N)<m:
 sum_{D(x)=0} N(x)W(x)/D'(x) = [z^{m-1}](NW mod D).
For W degree L<=m, the high-coefficient functional is a bilinear contraction
with the first L reciprocal coefficients of reversed D. Those coefficients
can be obtained in-place on the existing locator bank; phase accumulation
requires only mask-conditioned Clifford gates. Arbitrary dense masks are NOT
admitted and the monic normalization/synthesis is still a prerequisite.
"""
from collections import Counter
from functools import lru_cache
from .r45_projective import F, pmul, peval, prod, lx, phase_prod, node_chart
from .r41_series_transcript import unit_reciprocal_plan, execute_unit_plan
from .r42_syndrome_character import dual_tables, trace, interpolate, eval_poly
from .omega_tower_field import tensor as ftensor


def _check(m,L):
    if type(m) is not int or type(L) is not int or not 1<=m<=35 or not 0<=L<=m:raise ValueError('scope: 1<=m<=35 and 0<=L<=m')


def residue_value(n,D,W):
    """Independent word-level functional, no root search. Exact given assumptions."""
    m=len(n);L=len(W)-1;_check(m,L)
    if len(D)!=m+1 or D[-1]!=1 or any(type(x) is not int or not 0<=x<4096 for x in (*n,*D,*W)):raise ValueError('monic locator and field words required')
    H=execute_unit_plan([1]+list(D[-2:-2-L:-1] if L<m else D[-2::-1]),F)
    if len(H)!=L+1:raise ArithmeticError('reciprocal length')
    res=0
    for i,x in enumerate(n):
        for k,w in enumerate(W):
            j=i+k-(m-1)
            if j>=0:res^=F.mul(F.mul(x,w),H[j])
    return res


def root_sum_reference(n,D,W):
    """Direct independent root/reference derivative identity, checks assumptions."""
    m=len(n);_check(m,len(W)-1)
    if len(D)!=m+1 or D[-1]!=1:raise ValueError('monic locator')
    roots=[x for x in F.anti[:F.order] if peval(D,x)==0]
    if len(roots)!=m:raise ValueError('locator not split into distinct nonzero roots')
    der=[D[j] if j&1 else 0 for j in range(1,len(D))];z=0
    for x in roots:
        v=peval(der,x)
        if not v:raise ValueError('repeated root')
        z^=F.mul(F.mul(peval(n,x),peval(W,x)),F.inv(v))
    return z


def input_masks(m,W):
    """Competition masks M(x)=dual(xU(x)W(x)); U fixed by chart."""
    _check(m,len(W)-1);fw,_=dual_tables(12);U=node_chart(m)[0]
    return tuple(fw[F.mul(F.mul(x,peval(U,x)),peval(W,x))] for x in F.anti[:F.order])


def admit_masks(m,L,masks):
    """Classical preprocessing. Fit on L+1 anchors, check every 4095 location.
    No low-degree assumption is inferred from a partial fit. Returns None on
    refusal. Classical coefficient computation is not a quantum gate proof.
    """
    _check(m,L)
    if len(masks)!=4095 or any(type(x) is not int or not 0<=x<4096 for x in masks):raise ValueError('mask words')
    _,rv=dual_tables(12);U=node_chart(m)[0];xs=F.anti[:F.order]
    den=[F.mul(x,peval(U,x)) for x in xs]
    if any(not x for x in den):raise ArithmeticError('chart denominator zero')
    y=[F.mul(rv[r],F.inv(v)) for r,v in zip(masks,den)]
    W=tuple(interpolate(xs[:L+1],y[:L+1],F))
    if any(peval(W,x)!=v for x,v in zip(xs,y)):return None
    return W


def _word(i):return tuple(range(12*i,12*(i+1)))
def _reciprocal_word(m,i):
    if not 1<=i<=m:raise ValueError('reciprocal data index')
    return _word(2*m-i)


def _apply_reciprocal(m,ops):
    sq=tuple(F.square(1<<j) for j in range(12))
    for op,*idx in ops:
        if op=='MUL_XOR':a,b,c=map(lambda i:_reciprocal_word(m,i),idx);yield from prod(12,a,b,c)
        elif op=='SQR_XOR':a,b=map(lambda i:_reciprocal_word(m,i),idx);yield from lx(sq,a,b)
        else:raise ValueError('unsupported reciprocal op')


def residue_phase_gates(m,L,maskbase=0):
    """Full coefficient phase, preserving N and D; no clean scratch.

    Classical mask register k*12 holds dual(W_k). Gate list only depends on
    m,L, not mask values, i.e. different admitted masks use the same circuit.
    """
    _check(m,L);plan=unit_reciprocal_plan(L+1)
    yield from _apply_reciprocal(m,plan)
    for i in range(m):
        for k in range(max(0,m-1-i),L+1):
            j=i+k-(m-1);mask=tuple(range(maskbase+12*k,maskbase+12*(k+1)))
            if j==0:
                for q,b in zip(_word(i),mask):yield 'PZ',(q,),(b,)
            else:yield from phase_prod(12,_word(i),_reciprocal_word(m,j),mask)
    yield from _apply_reciprocal(m,reversed(plan))


def phase_cost(m,L):
    _check(m,L);c=Counter(q[0] for q in unit_reciprocal_plan(L+1))
    return dict(width=24*m,clean_scratch=0,reciprocal_products_forward=c['MUL_XOR'],
                ccx=2*c['MUL_XOR']*len(ftensor(12)),
                bilinear_phase_terms=sum(max(0,L-max(0,m-1-i)+1)-int(m-1-i<=L) for i in range(m)),
                known_mask_classical_bits=12*(L+1),
                scope='monic D and N already available; only admitted low-degree runtime masks')


def highest_mask_degree_coefficient(m,masks):
    """Compute coefficient of z^4094 of W directly by multiplicative DFT.
    Characteristic two means inverse of number 4095 is 1. Nonzero result is
    an exact refusal witness for every <=35 mask chart.
    """
    if len(masks)!=4095:raise ValueError('mask words')
    _,rv=dual_tables(12);U=node_chart(m)[0];z=0
    for x,r in zip(F.anti[:F.order],masks):
        # x*W(x)=rv[M(x)]/U(x)
        z^=F.mul(rv[r],F.inv(peval(U,x)))
    return z


def _overlap_term(a,b,c,src,dst):
    """XOR product of two possibly overlapping Boolean parity forms.
    Rank-one case is linear; independent case uses a two-pivot invertible
    frame, so no additional clean evaluation word is required.
    """
    if not(a and b and c):return
    p=(a&-a).bit_length()-1
    A=tuple(('CX',(src[j],src[p]),()) for j in range(len(src)) if j!=p and a>>j&1)
    yield from A
    targets=tuple(dst[j] for j in range(len(dst)) if c>>j&1)
    if a==b:
        for t in targets:yield 'CX',(src[p],t),()
        yield from reversed(A);return
    bb=b^((a^(1<<p)) if b>>p&1 else 0);avail=bb&~(1<<p)
    if not avail:raise ArithmeticError('independent frame')
    q=(avail&-avail).bit_length()-1
    B=tuple(('CX',(src[j],src[q]),()) for j in range(len(src)) if j!=q and bb>>j&1)
    T=tuple(('CX',(targets[0],t),()) for t in targets[1:]);yield from B;yield from T
    yield 'CCX',(src[p],src[q],targets[0]),()
    yield from reversed(T);yield from reversed(B);yield from reversed(A)


def _rect_update(m,q,ia,ib,la,lb,x,lo,coeffs):
    inds=tuple(sorted(set(range(ia,ib))|set(range(la,lb))));src=tuple(z for i in inds for z in _reciprocal_word(m,i));dst=tuple(z for i in range(lo,lo+len(coeffs)) for z in _reciprocal_word(m,i))
    if set(src)&set(dst):raise ArithmeticError('old-source/target overlap')
    A=[];B=[]
    for i in inds:
        for b in range(12):
            A.append(F.mul(F.power(x,q*(i-ia)),F.power(1<<b,q)) if ia<=i<ib else 0)
            B.append(F.mul(F.power(x,i-la),1<<b) if la<=i<lb else 0)
    for a,b,c in ftensor(12):
        u=sum(((v&a).bit_count()&1)<<j for j,v in enumerate(A));v=sum(((z&b).bit_count()&1)<<j for j,z in enumerate(B));w=sum(F.mul(c,z)<<(12*j) for j,z in enumerate(coeffs))
        yield from _overlap_term(u,v,w,src,dst)


@lru_cache(maxsize=36)
def _dual_plan(L):
    from .r44_dual_reciprocal import exponents,power_plan
    return tuple(op for r in exponents(L+1) for op in power_plan(L+1,1<<r,4096,True))


def _dual_reciprocal(m,ops):
    from .r44_dual_reciprocal import basis
    for op,*v in ops:
        if op=='L':q,i,j=v;yield from lx(tuple(F.power(1<<b,q) for b in range(12)),_reciprocal_word(m,i),_reciprocal_word(m,j));continue
        q,ia,ib,la,lb,lo,hi=v
        if op=='D':
            for i in range(ia,ib):
                for j in range(la,lb):
                    if lo<=q*i+j<hi:yield from _rect_update(m,q,i,i+1,j,j+1,0,q*i+j,(1,))
        elif op=='E':
            points=q*(ib-ia-1)+lb-la;offset=q*ia+la;jl=max(lo,offset);jh=min(hi,offset+points)
            for x,row in enumerate(basis(12,points)):
                coeffs=tuple(row[j-offset] for j in range(jl,jh))
                if any(coeffs):yield from _rect_update(m,q,ia,ib,la,lb,x,jl,coeffs)
        else:raise ValueError(op)


def residue_phase_dual_gates(m,L,maskbase=0):
    """Frobenius dual-power coefficient inversion, composed with shared frames.
    Like the unit-prefix route, no scratch and exact only for admitted W.
    """
    _check(m,L);plan=_dual_plan(L)
    yield from _dual_reciprocal(m,plan)
    for i in range(m):
        for k in range(max(0,m-1-i),L+1):
            j=i+k-(m-1);mask=tuple(range(maskbase+12*k,maskbase+12*(k+1)))
            if j==0:
                for q,b in zip(_word(i),mask):yield 'PZ',(q,),(b,)
            else:yield from phase_prod(12,_word(i),_reciprocal_word(m,j),mask)
    # Each abstract rectangle XORs a target slice disjoint from all sources.
    # Its internal terms commute; reversing the abstract rectangle order is exact.
    yield from _dual_reciprocal(m,reversed(plan))
