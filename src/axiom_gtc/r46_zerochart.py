"""Opt-in reversible projective zero-chart extraction.

All nonzero projective pairs are accepted; a zero numerator swaps with
the necessarily nonzero denominator prior to the original measured
scale. Explicit coherent flags are retained until reverse extraction.
No Z-basis data measurement. The layout exceeds 889 at m=35; see packed
head alphabet certificate, not a fully lowered compact implementation.
"""
from functools import lru_cache
from .r45_projective import (F, kappa, lx, prod, constant, swap, chart_gates,
                             scaleK_fast, scaleK)
from .r46_projected_tensor import projected_product84
from .r41_generic_oracle import _zero_toggle

@lru_cache(None)
def selector(word,flag,helpers):
    return tuple((o,q,()) for o,q in _zero_toggle(word,flag,helpers))

def measured_selector(word,flag,helpers,builder,erase=False):
    """Retain or erase exact zero flag with X-measurement debt repayment.
    Each conjunction is a product of unchanged inputs when HMR occurs;
    PCZ on its two controls pays the sign for every possible outcome.
    """
    if len(word)<2 or len(helpers)<len(word)-2:raise ValueError('zero selector workspace')
    for w in word:yield 'X',(w,),()
    chain=[]
    for i in range(1,len(word)):
        a=word[0] if i==1 else helpers[i-2]
        b=word[i]
        t=flag if i==len(word)-1 else helpers[i-1]
        chain.append((a,b,t))
    # Forward compute every conjunction, retain the final flag. Reverse
    # already owns that flag, so compute only its antecedents.
    for a,b,t in (chain[:-1] if erase else chain):yield 'CCX',(a,b,t),()
    for a,b,t in reversed(chain if erase else chain[:-1]):
        debt,g=builder.hmr((t,));yield from g
        yield 'PCZ',(a,b),debt
    for w in word:yield 'X',(w,),()

def conditional_swap(a,b,flag):
    for x,y in zip(a,b):
        yield 'CX',(x,y),()
        yield 'CCX',(flag,y,x),()
        yield 'CX',(x,y),()

def width(m,fast=True):
    return 24*m+48+int(fast)+m

def extract_zero_gates(m,builder,reverse=False,with_chart=True,fast=True,measured=True):
    """Exact gate stream, one clean selector per chart, no host choice."""
    if type(m) is not int or not 1<=m<=35:raise ValueError('node count')
    base=24*m;carry=tuple(range(base,base+24));scratch=tuple(range(base+24,base+48+int(fast)))
    flags=tuple(range(base+48+int(fast),base+48+int(fast)+m))
    if fast:
        from functools import partial
        scale=partial(scaleK_fast,projector=projected_product84)
    else:scale=scaleK
    if not reverse:
        if with_chart:yield from chart_gates(m)
        yield 'X',(carry[0],),()
        for i in range(m):
            slot=tuple(range(24*i,24*(i+1)));n=slot;d=carry
            if i:yield from scale(builder,n,d,scratch,False)
            for j in range(i):
                head=tuple(range(24*j,24*(j+1)));c=2*(i^j);cols=[F.mul(c,1<<b) for b in range(12)]
                yield from lx(cols,head[12:],head[:12]);yield from prod(24,head,n,d);yield from lx(cols,head[12:],head[:12])
                k=F.inv(kappa(i)^kappa(j));yield from constant(12,k,d[:12]);yield from constant(12,k,d[12:]);n,d=d,n
            if measured:yield from measured_selector(n,flags[i],scratch[:22],builder)
            else:yield from selector(n,flags[i],scratch[:22])
            yield from conditional_swap(n,d,flags[i])
            yield from scale(builder,d,n,scratch,True)
            if i%2==0:yield from swap(n,d)
    else:
        for i in range(m-1,-1,-1):
            slot=tuple(range(24*i,24*(i+1)));n=carry;d=slot
            if i%2==0:yield from swap(n,d);n,d=d,n
            yield from scale(builder,d,n,scratch,False)
            yield from conditional_swap(n,d,flags[i])
            if measured:yield from measured_selector(n,flags[i],scratch[:22],builder,True)
            else:yield from selector(n,flags[i],scratch[:22])
            for j in range(i-1,-1,-1):
                n,d=d,n;k=kappa(i)^kappa(j);yield from constant(12,k,d[:12]);yield from constant(12,k,d[12:])
                head=tuple(range(24*j,24*(j+1)));cols=[F.mul(2*(i^j),1<<b) for b in range(12)]
                yield from lx(cols,head[12:],head[:12]);yield from prod(24,head,n,d);yield from lx(cols,head[12:],head[:12])
            if i:yield from scale(builder,n,d,scratch,True)
        yield 'X',(carry[0],),()
        if with_chart:yield from chart_gates(m)[::-1]

def pack_heads(heads,flags,bits=24):
    """Injective radix-(2^bits+1) packing; only flag=1/head=0 is legal."""
    if len(heads)!=len(flags) or bits<=0:raise ValueError('shape')
    q=1<<bits;r=0
    for h,f in zip(heads,flags):
        if not 0<=h<q or f not in (0,1) or (f and h):raise ValueError('illegal head')
        r=r*(q+1)+(q if f else h)
    return r

def unpack_heads(value,m,bits=24):
    q=1<<bits
    if value<0 or value>=(q+1)**m:raise ValueError('invalid packed head')
    h=[];f=[]
    for i in range(m):
        value,d=divmod(value,q+1);f.append(int(d==q));h.append(d if d<q else 0)
    return h[::-1],f[::-1]

def packing_bound(m,bits=24):
    """Exact number of bits for all permitted head symbols, no gate claim."""
    return ((1<<bits)+1)**m-1

def solve_chart_pade(values):
    """Exact word-level proper rational interpolation with degree <=m.
    For legal words, cross-product equality follows from 2m distinct
    conjugate nodes and degree <=2m-1. Find any monic degree-m equation
    solution, reduce gcd to recover unique proper ratio. Not gate-lowered.
    """
    from .r45_projective import alpha,kmul, pdiv,trim
    m=len(values)
    if not 1<=m<=35:raise ValueError('node count')
    A=[]
    for i,y in enumerate(values):
        powers=[1]
        for j in range(m):powers.append(kmul(powers[-1],alpha(i)))
        row=powers[:m]+[kmul(y,z) for z in powers]
        A.extend([[z&4095 for z in row],[z>>12 for z in row]])
    piv=[];rank=0
    for j in range(2*m):
        idx=next((k for k in range(rank,2*m) if A[k][j]),None)
        if idx is None:continue
        A[idx],A[rank]=A[rank],A[idx]
        v=F.inv(A[rank][j]);A[rank]=[F.mul(v,z) for z in A[rank]]
        for k in range(2*m):
            if k!=rank and A[k][j]:
                v=A[k][j];A[k]=[x^F.mul(v,y) for x,y in zip(A[k],A[rank])]
        piv.append(j);rank+=1
    if any(row[-1] for row in A[rank:]):raise ValueError('inconsistent Padé chart')
    a=[0]*(2*m)
    for i,j in enumerate(piv):a[j]=A[i][-1]
    N=trim(a[:m]);D=trim(a[m:]+[1])
    g,h=D,N
    while h:g,h=h,pdiv(g,h)[1]
    N,r=pdiv(N,g);assert not r
    D,r=pdiv(D,g);assert not r
    c=F.inv(D[-1]);N=[F.mul(v,c) for v in N];D=[F.mul(v,c) for v in D]
    # Check the equations again after cancelling gcd to reject a pole at a node.
    from .r45_projective import pevalK
    for i,y in enumerate(values):
        d=pevalK(D,alpha(i))
        if not d or pevalK(N,alpha(i))!=kmul(y,d):raise ValueError('invalid reduced chart')
    return N,D,rank

def chart_error_values(values):
    """Exact word-level repair on legal GF4096 input; NOT a coherent decoder."""
    from .r45_projective import node_chart,peval
    N,D,rank=solve_chart_pade(values)
    U,_=node_chart(len(values))
    der=[D[j] if j&1 else 0 for j in range(1,len(D))]
    out={}
    for x in F.anti[:F.order]:
        if peval(D,x)==0:
            den=F.mul(x,F.mul(peval(U,x),peval(der,x)))
            if not den:raise ValueError('non-simple or zero root')
            v=F.mul(peval(N,x),F.inv(den))
            if not v:raise ValueError('zero residue')
            out[x]=v
    if len(out)!=len(D)-1:raise ValueError('not a split simple locator')
    return out,N,D,rank

def euclidean_pade(syndromes):
    """Alternative O(m²) word arithmetic, not gate-lowered.
    Compute G=polynomial part of Uf by convolution, then rational
    reconstruction of G modulo U using extended Euclid with degree stop.
    Independent of the dense chart solver and projective head synthesis.
    Returns monic reduced numerator/denominator and quotient degrees.
    """
    from .r45_projective import node_chart,pdiv,trim,padd,pmul,pmod
    if len(syndromes)%2 or not 2<=len(syndromes)<=70:raise ValueError('syndrome length')
    m=len(syndromes)//2;U,_=node_chart(m);G=[0]*(2*m)
    for i,v in enumerate(syndromes):
        for j,c in enumerate(U[i+1:]):G[j]^=F.mul(v,c)
    A,B=list(U),trim(G);u,v=[],[1];degrees=[]
    while len(B)>m:
        q,R=pdiv(A,B);degrees.append(len(q)-1)
        A,B=B,R;u,v=v,trim(padd(u,pmul(q,v)))
    N,D=B,v
    if not D or len(D)>m+1:raise ValueError('no bounded denominator')
    a,b=D,N
    while b:a,b=b,pdiv(a,b)[1]
    N,z=pdiv(N,a);assert not z
    D,z=pdiv(D,a);assert not z
    k=F.inv(D[-1]);N=[F.mul(k,z) for z in N];D=[F.mul(k,z) for z in D]
    if pmod(padd(N,pmul(G,D)),U):raise ValueError('rational congruence failed')
    return N,D,tuple(degrees)
