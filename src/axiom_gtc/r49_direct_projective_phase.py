"""Coherent direct rational root phase from the R48 projective polynomials.

No normalized evaluator is supplied and no Bezout chart is needed. The
root location, derivative, six-bit inverse norm and runtime-mask projection
are computed coherently in the shared 889-qubit layout. This is a generic
nonzero-pivot complete phase circuit, not exceptional-chart admission.
"""
from functools import lru_cache
from .r45_projective import (F,lin,norm,norm_phase,xor,frame,_linear,
                            tower,mul,constant,node_chart,peval)
from .omega_tower_field import tensor as ftensor,linmap
from .r42_syndrome_character import dual_tables,trace
from .r48_phase_credit import inverse_value,phase_inverse_credited,divide_value,multiply_exact_credit,divide_exact
from .r47_additive_root import _validate,subspace_values,conversion,_add,basis_polynomials
from .r41_series_gates import _word
from .r46_synthesis import layout,flat,bank,synth_gates
from .r47_extraction_debt import _paired_core

@lru_cache(None)
def tower_data():
    w,B,rev=tower(12,6,True)
    return B,rev,rev[mul(w,w^1,12)]

@lru_cache(None)
def projection_rows(v,branch):
    """Bilinear trace projection in tower-coordinate mask basis."""
    B,_,delta=tower_data();_,rv=dual_tables(6)
    rows=[]
    for j in range(12):
        c,d=(1<<j,0) if j<6 else (0,1<<(j-6))
        z=0
        for bit in range(12):
            p,q=(rv[1<<bit],0) if bit<6 else (0,rv[1<<(bit-6)])
            if branch==0:y=mul(p,c,6)^mul(q,d,6)
            else:y=mul(q,c,6)^mul(mul(delta,p,6)^q,d,6)
            if (v&y).bit_count()%2:z^=1<<bit
        rows.append(linmap(B,z))
    return tuple(rows)

def projection(builder,a,b,P,helper,raw_mask,scale,erase=False):
    """P is Tr-extension contraction before the GF64 reciprocal scale.

    Raw mask coordinates are never overwritten. The fixed denominator xU is
    composed into the classical parity rows, not substituted via host inputs.
    The same two rank-15 projections clean measured P by conditional Clifford
    phases, without repeating its nonlinear gates.
    """
    if erase:debt,ops=builder.hmr(P);yield from ops
    for branch in range(2):
        A=a[6*branch:6*branch+6]
        for u,v,c in ftensor(6):
            x,L=frame(u,A);L=tuple((o,q,()) for o,q in _linear(L))
            Y=tuple(('PCX',(b[j],helper),tuple(raw_mask[i] for i in range(12) if F.mul(scale,row)>>i&1))
                    for j,row in enumerate(projection_rows(v,branch)) if row)
            yield from L;yield from Y
            if erase:yield 'PCZ',(x,helper),tuple(debt[i] for i in range(6) if c>>i&1)
            else:
                fan=tuple(P[i] for i in range(6) if c>>i&1)
                C=tuple(('CX',(fan[0],z),()) for z in fan[1:])
                yield from C;yield 'CCX',(x,helper,fan[0]),();yield from C[::-1]
            yield from Y[::-1];yield from L[::-1]

@lru_cache(None)
def trace_rows():
    from .r41_series_transcript import Field
    f=Field(6)
    return tuple(sum(trace(f.mul(1<<i,1<<j),f)<<j for j in range(6)) for i in range(6))

def root_ratio_mark(builder,q,a,b,helpers,mask,scale):
    """q=D(x), a=N(x), b=D'(x). All inputs and scratch are restored."""
    if len(helpers)!=25:raise ValueError('25 clean scratch bits required')
    chains=helpers[:11];N=helpers[11:17];P=helpers[17:23];hy,ht=helpers[23:25]
    for w in q:yield 'X',(w,),()
    chain=[(q[0],q[1],chains[0])]+[(chains[i-2],q[i],chains[i-1]) for i in range(2,12)]
    for x,y,z in chain:yield 'CCX',(x,y,z),()
    flag=chains[-1]
    B,rev,delta=tower_data()
    yield from lin([rev[1<<i] for i in range(12)],a)
    yield from lin([rev[1<<i] for i in range(12)],b)
    u,v=b[:6],b[6:]
    yield from norm(12,u,v,N,delta)
    credit=yield from inverse_value(builder,6,N,P)
    # Conjugate denominator in place. Its normalizer is already retained.
    yield from xor(v,u)
    yield from projection(builder,a,b,P,hy,mask,scale)
    for i,form in enumerate(trace_rows()):
        L=tuple(('CX',(N[j],hy),()) for j in range(6) if form>>j&1)
        yield from L
        yield 'CCX',(P[i],hy,ht),();yield 'CZ',(flag,ht),()
        debt,g=builder.hmr((ht,));yield from g;yield 'PCZ',(P[i],hy),debt
        yield from L[::-1]
    yield from projection(builder,a,b,P,hy,mask,scale,True)
    yield from xor(v,u)
    debt,g=builder.hmr(N);yield from g
    yield from norm(12,u,v,N,delta)
    yield from phase_inverse_credited(builder,6,N,debt,P,(credit,))
    debt,g=builder.hmr(N);yield from g;yield from norm_phase(12,u,v,delta,debt)
    yield from lin(B,b);yield from lin(B,a)
    for x,y,z in reversed(chain):
        debt,g=builder.hmr((z,));yield from g;yield 'PCZ',(x,y),debt
    for w in q:yield 'X',(w,),()

def derivative_frame(m,basis,beta,optimize_linear=False):
    """Derivative of a leaf representation from untouched high blocks."""
    polys=basis_polynomials(m+1,12,basis)
    p1=_word(12,m+1);c1=polys[1][1]
    out=list(constant(12,c1,p1)) if c1!=1 else []
    for j in range(2,m+1):
        high=1<<(j.bit_length()-1)
        c=F.mul(polys[high][1],peval(polys[j^high],beta))
        out.extend(_add(12,c,_word(12,m+j),p1,optimize_linear))
    return tuple(out)

def scan(m,builder,basis=None,maskbase=0,optimize_linear=True,locations=None):
    """Rational-phase scan N,D, including the actual D leading word."""
    if not 1<=m<=35:raise ValueError('degree')
    basis=tuple(1<<i for i in range(12)) if basis is None else tuple(basis)
    _validate(12,basis)
    if builder.cbit<maskbase+4095*12:raise ValueError('input mask IDs')
    t=subspace_values(12,basis)
    nconv=conversion(m,12,basis,optimize_linear);nconv=nconv[:len(nconv)//2]
    dconv=conversion(m+1,12,basis,optimize_linear);dconv=dconv[:len(dconv)//2]
    conv=nconv+tuple((o,tuple(q+m*12 for q in qs),cl) for o,qs,cl in dconv)
    helpers=tuple(range((2*m+1)*12,(2*m+1)*12+25))
    p,q,b=_word(12,0),_word(12,m),_word(12,m+1)
    U,_=node_chart(m);locations=None if locations is None else frozenset(locations)
    def apply(k,hn,hd,z):
        for h,offset in ((hn,0),(hd,m)):
            for i in range(h):yield from _add(12,z,_word(12,offset+(1<<k)+i),_word(12,offset+i),optimize_linear)
    def rec(k,nn,nd,beta,path):
        if k<0:
            if beta and (locations is None or beta in locations):
                j=F.logs[beta];forms=derivative_frame(m,basis,beta,optimize_linear)
                yield from forms
                den=F.mul(beta,peval(U,beta))
                if not den:raise ArithmeticError('zero fixed root denominator')
                yield from root_ratio_mark(builder,q,p,b,helpers,tuple(range(maskbase+12*j,maskbase+12*(j+1))),F.inv(den))
                yield from forms[::-1]
            return
        ln,ld=min(nn,1<<k),min(nd,1<<k);hn,hd=max(0,nn-(1<<k)),max(0,nd-(1<<k))
        z=0
        if hn or hd:
            for j in range(k+1,12):
                if path>>j&1:z^=t[k][j]
            yield from apply(k,hn,hd,z)
        yield from rec(k-1,ln,ld,beta,path)
        if hn or hd:yield from apply(k,hn,hd,1)
        yield from rec(k-1,ln,ld,beta^basis[k],path^(1<<k))
        if hn or hd:yield from apply(k,hn,hd,z^1)
    yield from conv;yield from rec(11,m,m+1,0,0);yield from conv[::-1]

def paired_decoder(m,builder,basis=None,maskbase=0,optimize_linear=True):
    """Syndrome→extraction→synthesis→actual ratio phase→exact reversal.

    Generic full-weight chart only: deg D=m, all required pivots and low
    carry scale nonzero, simple split nonzero locator. No pre-normalized R.
    """
    if type(m) is not int or not 1<=m<=35:raise ValueError('degree')
    N,D,_=layout(m);wire=flat(N)+flat(D)+bank(24*m+24,25)
    if len(wire)!=24*m+37 or len(set(wire))!=len(wire):raise ValueError('layout')
    def middle():
        ledger={}
        yield from synth_gates(m,builder,optimized=True,debt=ledger,recursive_credit=True)
        for o,q,c in scan(m,builder,basis,maskbase,optimize_linear):
            yield o,tuple(wire[i] for i in q),c
        yield from synth_gates(m,builder,True,optimized=True,debt=ledger,recursive_credit=True)
        if ledger:raise ValueError('unsettled synthesis ledger')
    yield from _paired_core(m,builder,middle,True,True,(divide_value,multiply_exact_credit,divide_exact))
