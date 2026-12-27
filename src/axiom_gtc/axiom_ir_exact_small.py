"""Finite exact CX synthesis for bounded support (2–4 wires).

Breadth-first enumeration over GL(k,2), k<=4, certifies shortest paths with
all-to-all CNOT gates on the same active support. The physical mapping stays
unchanged; no spare wires or initialized state assumed.
"""
from collections import deque
from functools import lru_cache

from .axiom_ir_linear_network import matrix,commute_cancel


@lru_cache(maxsize=4)
def shortest_paths(n):
    if type(n) is not int or not 1<=n<=4:
        raise ValueError('support limit')
    start=tuple(1<<j for j in range(n));parents={start:None};q=deque([start])
    choices=[(a,b) for a in range(n) for b in range(n) if a!=b]
    while q:
        m=q.popleft()
        for a,b in choices:
            next_state=list(m);next_state[b]^=m[a];t=tuple(next_state)
            if t not in parents:
                parents[t]=(m,a,b);q.append(t)
    count=1
    for j in range(n):
        count*=2**n-2**j
    if len(parents)!=count:
        raise ValueError('incomplete GL enumeration')
    return parents


def synthesize(gates):
    orig=tuple(map(tuple,gates))
    if any(len(g)!=3 or g[0]!='CX' or g[1]==g[2] or any(type(w) is not int or w<0 for w in g[1:]) for g in orig):
        raise ValueError('invalid CX')
    active=sorted({w for g in orig for w in g[1:]})
    n=len(active)
    if n==0:
        return ()
    if n>4:
        raise ValueError('support limit')
    lookup={w:i for i,w in enumerate(active)}
    rows=matrix(((op,lookup[a],lookup[b]) for op,a,b in orig),n)
    p=shortest_paths(n);g=[];cursor=rows
    while p[cursor] is not None:
        cursor,a,b=p[cursor];g.append(('CX',active[a],active[b]))
    return tuple(reversed(g))


def optimize_exact_small(gates,n,*,max_window=12):
    """Shortest-path replace each support≤4 contiguous CX window.

    Partition legal maximal CX runs into independent banks; dynamic programming
    chooses a minimum-size concatenation of exact local templates or original
    single gates. Full linear map check guards every entire region afterward.
    This is optimal only within the stated partition/window model.
    """
    if not 2<=max_window<=32 or not 1<=n<=24:
        raise ValueError('bounds')
    out=[];banks=[[],[],[]];stats={'checked_windows':0,'saved':0,'regions':0}
    def flush():
        for i,run in enumerate(banks):
            if not run:
                continue
            l=len(run);cost=[0]*(l+1);next_step=[None]*l
            for j in range(l-1,-1,-1):
                best=(1+cost[j+1],j+1,tuple(run[j:j+1]));active=set()
                for k in range(j,min(j+max_window,l)):
                    active.update(run[k][1:])
                    if len(active)>4:
                        break
                    if k==j:continue
                    p=synthesize(run[j:k+1]);stats['checked_windows']+=1
                    proposal=(len(p)+cost[k+1],k+1,p)
                    if proposal[0]<best[0]:best=proposal
                cost[j]=best[0];next_step[j]=best[1:]
            pos=0;compiled=[]
            while pos<l:
                pos,ops=next_step[pos];compiled.extend(ops)
            if matrix(compiled,n,i*n)!=matrix(run,n,i*n):
                raise ValueError('exact regional map mismatch')
            stats['regions']+=1;stats['saved']+=len(run)-len(compiled)
            out.extend(compiled);run.clear()
    for gate in gates:
        g=tuple(gate)
        if not g or g[0] not in ('CX','CCX') or len(g)!=(3 if g[0]=='CX' else 4) or any(type(q) is not int or not 0<=q<3*n for q in g[1:]) or len(set(g[1:]))!=len(g[1:]):
            raise ValueError('invalid gate')
        if g[0]=='CX':
            if g[1]//n!=g[2]//n:raise ValueError('cross-bank')
            banks[g[1]//n].append(g)
        else:
            flush();out.append(g)
    flush();h,removed=commute_cancel(out);stats['commute_canceled']=removed
    return h,stats
