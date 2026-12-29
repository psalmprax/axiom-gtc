"""Exact rolling parity frames for the symmetric rank-product tensor.

Every rank term uses parity on each input and an output XOR vector. Terms
commute (unchanged input operands, XOR target), so order can be chosen for
linear-frame cost. Keep a pivot while it belongs to successive masks;
update only their symmetric difference. A dynamic program chooses pivots
globally for a fixed order. The frame restores at the end even when every
nonlinear gate is disabled.
"""
from functools import lru_cache
from collections import Counter
from random import Random
from .omega_tower_field import tensor

def bitids(mask):
    while mask:
        low=mask&-mask;yield low.bit_length()-1;mask^=low

def pivot_path(masks):
    if not masks:return 0,()
    prev={p:masks[0].bit_count()-1 for p in bitids(masks[0])};parents=[]
    for a,b in zip(masks,masks[1:]):
        p0=min(prev,key=prev.get);switch=prev[p0]+a.bit_count()+b.bit_count()-2
        diff=(a^b).bit_count();nxt={};par={}
        for p in bitids(b):
            same=prev.get(p,10**18)+diff
            if same<=switch:nxt[p]=same;par[p]=p
            else:nxt[p]=switch;par[p]=p0
        prev=nxt;parents.append(par)
    p=min(prev,key=prev.get);cost=prev[p]+masks[-1].bit_count()-1;route=[p]
    for par in parents[::-1]:p=par[p];route.append(p)
    return cost,tuple(route[::-1])

def _edge(a,b):
    return sum((x^y).bit_count() if x&y else x.bit_count()+y.bit_count()-2 for x,y in zip(a,b))

@lru_cache(None)
def order_for(terms,tries=12):
    N=len(terms);rng=Random(4401);E=[[_edge(a,b) for b in terms] for a in terms];zero=tuple(sum(x.bit_count()-1 for x in t) for t in terms)
    def score(p):return zero[p[0]]+zero[p[-1]]+sum(E[a][b] for a,b in zip(p,p[1:]))
    best=(10**18,tuple(range(N)))
    for start in range(min(tries,N)):
        seed=start if start<min(6,N) else rng.randrange(N)
        remaining=set(range(N));remaining.remove(seed);p=[seed]
        while remaining:
            j=min(remaining,key=lambda j:(E[p[-1]][j],zero[j],j));remaining.remove(j);p.append(j)
        # 2-opt path, including virtual identity endpoints.
        for _ in range(3):
            improve=False
            for i in range(N-1):
                for j in range(i+1,N):
                    old=(zero[p[i]] if i==0 else E[p[i-1]][p[i]])+(zero[p[j]] if j==N-1 else E[p[j]][p[j+1]])
                    new=(zero[p[j]] if i==0 else E[p[i-1]][p[j]])+(zero[p[i]] if j==N-1 else E[p[i]][p[j+1]])
                    if new<old:p[i:j+1]=reversed(p[i:j+1]);improve=True
            if not improve:break
        ordered=tuple(terms[j] for j in p)
        exact=sum(pivot_path(tuple(t[i] for t in ordered))[0] for i in range(3))
        if exact<best[0]:best=(exact,tuple(p))
    return best[1]

@lru_cache(None)
def base_order(d):return order_for(tensor(d))

def rolling_plan(terms,order=None):
    if order is None:order=order_for(terms)
    ordered=tuple(terms[i] for i in order)
    pairs=[pivot_path(tuple(t[i] for t in ordered)) for i in range(3)]
    return ordered,tuple(p[1] for p in pairs),sum(p[0] for p in pairs)

def _frame_change(old,pold,new,pnew,qs,target=False):
    def emit(mask,p):
        for i in bitids(mask & ~(1<<p)):
            yield 'CX',(qs[p],qs[i]) if target else (qs[i],qs[p])
    if old and new and pold==pnew:yield from emit(old^new,pold)
    else:
        if old:yield from emit(old,pold)
        if new:yield from emit(new,pnew)

def rolling_gates(terms,left,right,target,order=None):
    ordered,piv,_=rolling_plan(tuple(terms),order);old=(0,0,0);prev=(0,0,0);regs=(left,right,target)
    for i,term in enumerate(ordered):
        pp=tuple(piv[j][i] for j in range(3))
        for j in range(3):yield from _frame_change(old[j],prev[j],term[j],pp[j],regs[j],j==2)
        yield 'CCX',tuple(regs[j][pp[j]] for j in range(3));old=term;prev=pp
    for j in range(3):yield from _frame_change(old[j],prev[j],0,0,regs[j],j==2)

@lru_cache(None)
def product_template(d):
    return tuple((o,q,None,None) for o,q in rolling_gates(tensor(d),tuple(range(d)),tuple(range(d,2*d)),tuple(range(2*d,3*d)),base_order(d)))

def product(a,b,c,d):
    wires=tuple(a)+tuple(b)+tuple(c)
    for o,q,*_ in product_template(d):yield o,tuple(wires[i] for i in q)

# Deterministic greedy coordinate transvections followed by exact-path local
# search (seed 4412); recorded explicit certificate avoids rerunning search.
OPT12_TRANSVECTIONS=((2,10,6),(2,1,7),(2,6,2),(2,2,3))
OPT12_ORDER=(24,33,40,41,22,25,37,5,10,12,29,38,23,15,32,19,16,31,6,30,34,1,4,13,7,28,36,17,39,3,20,35,21,2,14,8,18,9,11,27,26,0)

@lru_cache(None)
def selected_template(d):
    if d!=12:return product_template(d)
    terms=tensor(d);pre=[]
    for op,a,b in OPT12_TRANSVECTIONS:
        U=[]
        for v in terms:
            row=list(v)
            if op<2:row[op]^=((row[op]>>b)&1)<<a
            else:row[op]^=((row[op]>>a)&1)<<b
            U.append(tuple(row))
        terms=tuple(U);pre.append(('CX',(op*d+a,op*d+b)))
    core=tuple(rolling_gates(terms,tuple(range(d)),tuple(range(d,2*d)),tuple(range(2*d,3*d)),OPT12_ORDER))
    result=tuple((o,q,None,None) for o,q in tuple(pre)+core+tuple(pre[::-1]))
    assert Counter(o for o,*_ in result)=={'CX':488,'CCX':42}
    return result
