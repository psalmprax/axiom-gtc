"""Opt-in constant-width additive subspace-polynomial root scan.

The novel polynomial basis is inspired by the additive FFT used in
arXiv:2207.11079 and arXiv:1708.09746. This is a separate reversible
truncated traversal, not a reproduction of their decoders.

Input/output and runtime-mask interface match r45_measured_root.scan.
All coefficient and butterfly operations are Clifford linear maps;
CCX count is unchanged. The aim is to remove repeated CX work in the
root scan while preserving the previous normalized-evaluator promise.
"""
from collections import Counter
from functools import lru_cache
from random import Random
from .r41_series_transcript import Field
from .r41_series_gates import _word
from .r45_projective import constant, lx
from .r45_measured_root import root_mark

@lru_cache(None)
def _field(d):return Field(d)

def _powerset_xors(basis):
    out=[0]
    for x in basis:out.extend(y^x for y in out[:])
    return out

def _validate(d,basis):
    if len(basis)!=d or any(type(x) is not int or not 1<=x<(1<<d) for x in basis):raise ValueError('basis')
    if len(set(_powerset_xors(basis)))!=1<<d:raise ValueError('dependent basis')

@lru_cache(None)
def multiplier_weights(d,optimize_linear=False):
    f=_field(d)
    if optimize_linear:return tuple(len(_xor_gates_optimized(d,c)) for c in range(f.size))
    return tuple(sum(f.mul(c,1<<i).bit_count() for i in range(d)) for c in range(f.size))

@lru_cache(None)
def subspace_values(d,basis):
    """t_k(v_j)=normalized subspace polynomial, zero for j<k, one at k."""
    _validate(d,basis);f=_field(d);cur=list(basis);out=[]
    for k in range(d):
        c=cur[k];assert c
        ci=f.inv(c);out.append(tuple(f.mul(ci,a) for a in cur));
        cur=[f.square(a)^f.mul(c,a) for a in cur]
    return tuple(out)

@lru_cache(None)
def butterfly_cx(m,d,basis,optimize_linear=False):
    """Exact scalar XOR-accumulation CX count, both coefficient banks."""
    if not 1<=m<=(1<<d):raise ValueError('m')
    w=multiplier_weights(d,optimize_linear);t=subspace_values(d,basis);count=0
    for k in range(d):
        h=max(0,min(m,1<<(k+1))-(1<<k))
        if h:count+=2*h*sum(w[c]+d+w[c^1] for c in _powerset_xors(t[k][k+1:]))
    return count

@lru_cache(None)
def basis_polynomials(m,d,basis):
    """Polynomial coefficients of X_i(x)=product t_j(x)^bit_j(i)."""
    if not 1<=m<=(1<<d):raise ValueError('m')
    f=_field(d);_validate(d,basis);t=[];s=[0,1]
    def evaluate(p,x):
        v=0
        for a in reversed(p):v=f.mul(v,x)^a
        return v
    def pmul(a,b):
        o=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            if x:
                for j,y in enumerate(b):
                    if y:o[i+j]^=f.mul(x,y)
        return o
    for k in range((m-1).bit_length()):
        c=evaluate(s,basis[k]);assert c
        t.append([f.mul(f.inv(c),a) for a in s]);
        nexts=[0]*(2*len(s)-1)
        for i,a in enumerate(s):nexts[2*i]^=f.square(a);nexts[i]^=f.mul(c,a)
        s=nexts
    p=[[1]]
    for i in range(1,m):
        b=i&-i;j=b.bit_length()-1
        p.append(pmul(p[i^b],t[j]))
        assert len(p[-1])==i+1 and p[-1][-1]
    return tuple(tuple(x) for x in p)

@lru_cache(None)
def _xor_gates(d,c):
    return tuple(lx([_field(d).mul(c,1<<i) for i in range(d)],tuple(range(d)),tuple(range(d,2*d))))

@lru_cache(None)
def _xor_gates_optimized(d,c):
    """Lossless greedy row/column conjugation of the addition matrix.

    Source pre-CNOT i->j right-multiplies the middle matrix by the same
    involution (column i ^= j); destination i->j left-multiplies it
    (row j ^= i). Each pre operation costs two CX including its inverse.
    We admit strictly profitable moves only, so never lose to direct XOR.
    """
    f=_field(d);cols=[f.mul(c,1<<i) for i in range(d)]
    def row_view():return [sum(((v>>i)&1)<<j for j,v in enumerate(cols)) for i in range(d)]
    rows=row_view();src_pre=[];dst_pre=[]
    while True:
        best=(0,0,0,0)
        for mode,vecs in ((0,cols),(1,rows)):
            for i,a in enumerate(vecs):
                for j,b in enumerate(vecs):
                    if i==j:continue
                    gain=a.bit_count()-(a^b).bit_count()-2
                    if gain>best[0]:best=(gain,mode,i,j)
        if best[0]==0:break
        _,mode,i,j=best
        if mode==0:
            cols[i]^=cols[j];rows=row_view();src_pre.append(('CX',(i,j),()))
        else:
            rows[i]^=rows[j];cols=[sum(((v>>k)&1)<<r for r,v in enumerate(rows)) for k in range(d)];dst_pre.append(('CX',(d+j,d+i),()))
    middle=[('CX',(i,d+j),()) for i,v in enumerate(cols) for j in range(d) if v>>j&1]
    result=tuple(src_pre+dst_pre+middle+dst_pre[::-1]+src_pre[::-1])
    assert len(result)<=len(_xor_gates(d,c))
    return result

def _add(d,c,src,dst,optimize_linear=False):
    if not c:return
    wires=tuple(src)+tuple(dst)
    gates=_xor_gates_optimized(d,c) if optimize_linear else _xor_gates(d,c)
    for o,q,cl in gates:yield o,tuple(wires[i] for i in q),cl

@lru_cache(None)
def conversion(m,d,basis,optimize_linear=False):
    """Triangular basis conversion for both banks; exact in place."""
    f=_field(d);polys=basis_polynomials(m,d,basis);ops=[]
    # Descending leading coefficient subtraction; char 2 minus is XOR.
    for i in range(m-1,-1,-1):
        ci=f.inv(polys[i][-1]);word=_word(d,i)
        if ci!=1:ops.extend(constant(d,ci,word))
        for j,c in enumerate(polys[i][:-1]):
            if c:ops.extend(_add(d,c,word,_word(d,j),optimize_linear))
    both=tuple(ops)+tuple((o,tuple(q+m*d for q in qs),cl) for o,qs,cl in ops)
    return both

def predicted_cost(m,d,basis,optimize_linear=False):
    c=Counter(o for o,_,_ in conversion(m,d,basis,optimize_linear))
    return {'CX':butterfly_cx(m,d,basis,optimize_linear)+2*c['CX'],'SWAP':2*c['SWAP'],
            'CCX':((1<<d)-1)*(d-1)}


def choose_basis(m,d,attempts=128,seed=47051,optimize_linear=False):
    """Bounded reproducible geometry search. Optimizes estimated actual CX.

    Search point bases, not quantum carrier dimensionality. The independent
    simulator verifies the chosen traversal rather than trusting this count.
    """
    r=Random(seed);base=tuple(1<<i for i in range(d));pool={base,base[::-1]}
    for _ in range(attempts):
        a=list(base)
        for _ in range(3*d):
            i,j=r.sample(range(d),2);a[i]^=a[j]
        r.shuffle(a);pool.add(tuple(a))
    # Butterfly count dominates for full-size scans. Evaluate exact conversion
    # on 16 best and standard/reversed bases; report bounded search explicitly.
    shortlist=sorted(pool,key=lambda b:(butterfly_cx(m,d,b,optimize_linear),b))[:16]+[base,base[::-1]]
    best=min(set(shortlist),key=lambda b:(predicted_cost(m,d,b,optimize_linear)['CX'],predicted_cost(m,d,b,optimize_linear)['SWAP'],b))
    return best,{'tested_bases':len(pool),'full_conversion_candidates':len(set(shortlist)),
                 'standard':predicted_cost(m,d,base,optimize_linear),'reversed':predicted_cost(m,d,base[::-1],optimize_linear),
                 'winner':predicted_cost(m,d,best,optimize_linear),'seed':seed,'optimize_linear':optimize_linear}


def scan(m,d,builder,basis=None,maskbase=0,optimize_linear=False):
    """Truncated in-place additive FFT tree, leaves consume and erase root flag.

    The polynomial banks contain R and lower D coefficients, in original
    monomial basis on entry and exit. D's fixed monic x^m term is added at
    each evaluation leaf, then erased. Original masks use multiplicative
    field order (Field.anti), regardless of the new traversal order.
    """
    if not 1<=m<=(1<<d):raise ValueError('m')
    f=_field(d);basis=tuple(1<<i for i in range(d)) if basis is None else tuple(basis)
    if builder.cbit < maskbase+f.order*d:raise ValueError('HMR overlaps input masks')
    t=subspace_values(d,basis);conv=conversion(m,d,basis,optimize_linear);base=2*m*d
    helpers=tuple(range(base,base+d-1));p=_word(d,0);q=_word(d,m)
    def apply(k,h,z):
        # X_i = X_{i mod 2^k} * t_k^{bit_k}. Inputs to each
        # butterfly are lower and truncated upper coefficient halves.
        for i in range(h):
            for offset in (0,m):yield from _add(d,z,_word(d,offset+(1<<k)+i),_word(d,offset+i),optimize_linear)
    def rec(k,n,beta,path):
        if k<0:
            if not beta:return # DQI excludes x=0.
            v=f.power(beta,m)
            flips=tuple(('X',(q[i],),()) for i in range(d) if v>>i&1)
            yield from flips
            j=f.logs[beta]
            yield from root_mark(builder,q,p,tuple(range(maskbase+j*d,maskbase+(j+1)*d)),helpers)
            yield from flips
            return
        lower=min(n,1<<k);h=max(0,n-(1<<k));z=0
        if h:
            for j in range(k+1,d):
                if path>>j&1:z^=t[k][j]
            yield from apply(k,h,z)
        yield from rec(k-1,lower,beta,path)
        if h:yield from apply(k,h,1)
        yield from rec(k-1,lower,beta^basis[k],path^(1<<k))
        if h:yield from apply(k,h,z^1)
    yield from conv
    yield from rec(d-1,m,0,0)
    yield from conv[::-1]
