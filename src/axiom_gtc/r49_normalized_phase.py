"""Coherent normalized evaluator phase with the original DQI runtime masks.

R is N/D' mod D, so the fixed x U(x) denominator is compiled into raw
classical mask parity forms. An optional exact syndrome-character split
uses 2m fixed anchors, removes those sites, applies their phase directly to
the original syndrome, and evaluates the residual mask in classical
additive subspace coordinates. All extra classical bits are uncomputed.
"""
from functools import lru_cache
from .r45_projective import F,peval,node_chart
from .r42_syndrome_character import dual_tables,trace,interpolate
from .r47_additive_root import _validate,_add,conversion,subspace_values,_powerset_xors
from .r41_series_gates import _word

BASIS=(2786,1256,658,2138,195,6,648,3593,1232,2713,2122,3561)

@lru_cache(None)
def anchors(m,basis=BASIS):
    """Fixed additive blocks, all nonzero, no mask-dependent selection."""
    xs=[x for x in _powerset_xors(basis) if x]
    return tuple(xs[:2*m])

@lru_cache(None)
def interpolation_forms(m,basis=BASIS):
    xs=anchors(m,basis);n=2*m;_,rv=dual_tables(12)
    columns=[interpolate(xs,[int(i==j) for i in range(n)],F) for j in range(n)]
    out=[]
    for j,x in enumerate(xs):
        for bit in range(12):
            z=F.mul(rv[1<<bit],F.inv(x))
            out.append(sum(F.mul(c,z)<<(12*i) for i,c in enumerate(columns[j])))
    return tuple(out)

def character_compute(m,maskbase,coeffbase,basis=BASIS,reverse=False):
    """Create/destroy u-coefficients by XOR-only classical interpolation."""
    forms=interpolation_forms(m,basis);xs=anchors(m,basis)
    if not reverse:
        for i in range(24*m):yield 'BIT_STORE0',(),(coeffbase+i,)
    for j,x in enumerate(xs):
        jmask=maskbase+12*F.logs[x]
        for b in range(12):
            v=forms[12*j+b]
            while v:
                i=(v&-v).bit_length()-1;yield 'BIT_INVERT',(),(coeffbase+i,jmask+b);v^=1<<i

def character_phase(m,coeffbase):
    fw,_=dual_tables(12)
    for i in range(2*m):
        for b in range(12):
            forms=tuple(coeffbase+12*i+j for j in range(12) if fw[1<<b]>>j&1)
            yield 'PZ',(12*i+b,),forms

def _classical(gates,offset=0):
    for o,q,c in gates:
        if c:raise ValueError('unexpected quantum control')
        q=tuple(offset+x for x in q)
        if o=='CX':yield 'BIT_INVERT',(),(q[1],q[0])
        elif o=='SWAP':
            yield 'BIT_INVERT',(),(q[1],q[0]);yield 'BIT_INVERT',(),(q[0],q[1]);yield 'BIT_INVERT',(),(q[1],q[0])
        else:raise ValueError('nonlinear basis map')

def _single_conversion(n,basis,opt):
    C=conversion(n,12,basis,opt);return C[:len(C)//2]

def _raw_root(builder,q,r,helpers,maskbase,x,Ux,coeffbase=None):
    if not Ux:raise ValueError('zero U(x)')
    scale=F.inv(F.mul(x,Ux));fw,_=dual_tables(12)
    for w in q:yield 'X',(w,),()
    chain=[(q[0],q[1],helpers[0])]+[(helpers[i-2],q[i],helpers[i-1]) for i in range(2,12)]
    for a,b,c in chain:yield 'CCX',(a,b,c),()
    flag=chain[-1][-1]
    for i,w in enumerate(r):
        v=F.mul(scale,1<<i);forms=tuple(maskbase+j for j in range(12) if v>>j&1)
        if coeffbase is not None:
            v2=fw[F.mul(x,v)]
            forms+=tuple(coeffbase+j for j in range(12) if v2>>j&1)
        yield 'PCZ',(flag,w),forms
    for a,b,c in reversed(chain):
        debt,g=builder.hmr((c,));yield from g;yield 'PCZ',(a,b),debt
    for w in q:yield 'X',(w,),()

def scan(m,builder,basis=BASIS,maskbase=0,optimize_linear=True,coeffbase=None):
    """Input logical N/R bank followed by full projective D then 11 helpers.

    When coeffbase is supplied, coefficients must already be initialized by
    character_compute, and the original syndrome phase must have been paid.
    """
    if not 1<=m<=35:raise ValueError('degree')
    _validate(12,basis)
    if builder.cbit<maskbase+4095*12 or (coeffbase is not None and builder.cbit<coeffbase+24*m):raise ValueError('classical namespace')
    t=subspace_values(12,basis);nconv=_single_conversion(m,basis,optimize_linear)
    dconv=_single_conversion(m+1,basis,optimize_linear)
    conv=nconv+tuple((o,tuple(q+m*12 for q in qs),cl) for o,qs,cl in dconv)
    ucconv=_single_conversion(2*m,basis,optimize_linear) if coeffbase is not None else ()
    skip=set(anchors(m,basis)) if coeffbase is not None else set()
    helpers=tuple(range((2*m+1)*12,(2*m+1)*12+11));r,q=_word(12,0),_word(12,m)
    U,_=node_chart(m)
    def apply(k,hn,hd,hu,z):
        for h,offset in ((hn,0),(hd,m)):
            for i in range(h):yield from _add(12,z,_word(12,offset+(1<<k)+i),_word(12,offset+i),optimize_linear)
        if coeffbase is not None:
            for i in range(hu):yield from _classical(_add(12,z,_word(12,(1<<k)+i),_word(12,i),optimize_linear),coeffbase)
    def rec(k,nn,nd,nu,beta,path):
        if k<0:
            if beta and beta not in skip:
                j=F.logs[beta];yield from _raw_root(builder,q,r,helpers,maskbase+12*j,beta,peval(U,beta),coeffbase)
            return
        ln,ld,lu=min(nn,1<<k),min(nd,1<<k),min(nu,1<<k)
        hn,hd,hu=max(0,nn-(1<<k)),max(0,nd-(1<<k)),max(0,nu-(1<<k))
        z=0
        if hn or hd or hu:
            for j in range(k+1,12):
                if path>>j&1:z^=t[k][j]
            yield from apply(k,hn,hd,hu,z)
        yield from rec(k-1,ln,ld,lu,beta,path)
        if hn or hd or hu:yield from apply(k,hn,hd,hu,1)
        yield from rec(k-1,ln,ld,lu,beta^basis[k],path^(1<<k))
        if hn or hd or hu:yield from apply(k,hn,hd,hu,z^1)
    yield from conv
    if coeffbase is not None:yield from _classical(ucconv,coeffbase)
    yield from rec(11,m,m+1,2*m if coeffbase is not None else 0,0,0)
    if coeffbase is not None:yield from _classical(ucconv[::-1],coeffbase)
    yield from conv[::-1]
