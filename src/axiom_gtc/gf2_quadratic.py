"""Exact rank-factorization of quadratic Boolean polynomials.

Symplectic elimination computes pairs of independent linear forms; every
product is expanded over the Boolean ring x_i^2=x_i. An independent finite
field rank routine in GTC checks the bilinear rank, and expansion checks the
entire polynomial including induced linear terms.
"""
from .modular import finite_field_rank

def bits(x):
    return [i for i in range(x.bit_length()) if x>>i&1]

def product(a,b):
    ans=set()
    for i in bits(a):
        for j in bits(b):
            m=(1<<i)|(1<<j)
            if m in ans:ans.remove(m)
            else:ans.add(m)
    return ans

def decompose(poly,n,*,pivot=0):
    poly=frozenset(poly)
    if type(n) is not int or not 1<=n<=64 or any(type(m) is not int or m<0 or m.bit_length()>n or m.bit_count()>2 for m in poly):
        raise ValueError("invalid bounded quadratic polynomial")
    adjacency=[0]*n
    for m in poly:
        if m.bit_count()==2:
            i,j=bits(m);adjacency[i]^=1<<j;adjacency[j]^=1<<i
    rank=finite_field_rank([[int(v>>j&1) for j in range(n)] for v in adjacency],2)
    remain=set(poly);factors=[]
    while edges:=sorted(m for m in remain if m.bit_count()==2):
        i,j=bits(edges[pivot%len(edges)])
        a,b=1<<i,1<<j
        for m in edges:
            if m>>j&1 and not m>>i&1:a^=m^(1<<j)
            if m>>i&1 and not m>>j&1:b^=m^(1<<i)
        assert a!=b and a and b
        factors.append((a,b));remain^=product(a,b)
    # Exact rank/2 and reconstruction, not just numerical agreement.
    if len(factors)*2!=rank:raise ArithmeticError("rank mismatch")
    rebuilt=set(remain)
    for a,b in factors:rebuilt^=product(a,b)
    if rebuilt!=set(poly):raise ArithmeticError("certificate mismatch")
    return tuple(factors),tuple(sorted(remain)),rank

def _rank_quadratic(poly,n):
    rows=[0]*n
    for m in poly:
        if m.bit_count()==2:
            i,j=bits(m);rows[i]^=1<<j;rows[j]^=1<<i
    base={}
    for v in rows:
        while v:
            k=v.bit_length()-1
            if k not in base:base[k]=v;break
            v^=base[k]
    return len(base)//2

def joint_decompose(polys,n,*,pivot=0,max_controls=6,max_trials=120_000):
    """Bounded multi-output tensor term search, exact residual completion.

    Discover a shared product that reduces rank in several output slices.
    A single term is applied to an output direction, not duplicated in each
    coordinate. No global optimality claim. Work bounded by trial count.
    """
    polys=tuple(frozenset(p) for p in polys);rest=[set(p) for p in polys]
    if any(m.bit_count()>2 or m<0 or m.bit_length()>n for p in polys for m in p):raise ValueError("not quadratic")
    support=sorted({i for p in polys for m in p if m.bit_count()==2 for i in bits(m)})
    if len(support)>max_controls:raise ValueError("joint factor search control bound")
    masks=[sum(1<<support[i] for i in bits(m)) for m in range(1,1<<len(support))]
    options=[]
    for i,a in enumerate(masks):
        for b in masks[i+1:]:
            p=product(a,b)
            if any(m.bit_count()==2 for m in p):options.append((a,b,p))
    work=0;terms=[]
    while options:
        ranks=[_rank_quadratic(p,n) for p in rest];best=0;ties=[]
        for a,b,p in options:
            work+=len(rest)
            if work>max_trials:break
            targets=tuple(i for i,r in enumerate(rest) if _rank_quadratic(r^p,n)<ranks[i])
            gain=len(targets)-1
            if gain>best:best=gain;ties=[]
            if gain==best and gain>0:ties.append((a,b,p,targets))
        if not ties:break
        a,b,p,ts=ties[pivot%len(ties)];terms.append((a,b,ts))
        for i in ts:rest[i]^=p
        if work>max_trials:break
    for i,p in enumerate(rest):
        factors,linear,_=decompose(p,n,pivot=pivot)
        terms.extend((a,b,(i,)) for a,b in factors);rest[i]=set(linear)
    rebuilt=[set(p) for p in rest]
    for a,b,ts in terms:
        for i in ts:rebuilt[i]^=product(a,b)
    if [set(p) for p in polys]!=rebuilt:raise ArithmeticError("joint reconstruction mismatch")
    return tuple(terms),tuple(tuple(sorted(p)) for p in rest),work
