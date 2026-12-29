"""Explore equivalent tensor decompositions without requiring an immediate gain.

Neutral moves are translations in the joint constraint and pair-incidence
kernel, with the zero column fixed if it has no partner. A move changes
the representation but not the third-order tensor or T count. A bounded
beam uses additive pair energy as a proposal heuristic; only independently
certified improvement is returned.
"""
from collections import defaultdict,Counter
from random import Random
from .r38_collective_phase import optimize_collective
from .verified_tensor_pair_elimination import _constraints,_dual,_insert,_odd_masks
from .intrinsic_phase_rank import _odd_tensor


def _pairs(cols):
    groups=defaultdict(list)
    for i,a in enumerate(cols):
        for j in range(i+1,len(cols)): groups[a^cols[j]].append((i,j))
    return groups


def _energy(masks):
    counts=Counter(a^b for i,a in enumerate(masks) for b in masks[i+1:])
    # collision energy favors multiple pair opportunities, independent of coordinates
    return sum(k*(k-1)//2 for k in counts.values()),max(counts.values(),default=0)


def neutral_candidates(n,masks,*,direction_cap=64,witness_cap=8,beam=2):
    masks=tuple(masks)
    if type(n) is not int or not 1<=n<=256 or len(masks)>256 or any(type(x) is not int or not 0<=x<1<<n for x in masks):raise ValueError('width, masks or work cap')
    if not 1<=direction_cap<=512 or not 1<=witness_cap<=32 or not 1<=beam<=8:raise ValueError('scope')
    current=_odd_masks(masks);target=_odd_tensor(current);cols=list(current)+[0];m=len(cols)
    rows=[sum(1<<j for j,x in enumerate(cols) if x>>i&1) for i in range(n)]
    groups=_pairs(cols);ranked=[];seen={current};rng=Random(38303)
    for z,pairs in sorted(groups.items(),key=lambda g:(-len(g[1]),g[0].bit_count(),g[0]))[:direction_cap]:
        piv=_constraints(rows,z,m)
        for i,j in pairs:_insert((1<<i)|(1<<j),piv)
        if not any(m-1 in p for p in pairs):_insert(1<<(m-1),piv)
        free=[i for i in range(m) if i not in piv]
        if not free:continue
        vs=[_dual(piv,f) for f in free[:witness_cap]]
        if len(vs)>1:
            vs+= [vs[rng.randrange(len(vs))]^vs[rng.randrange(len(vs))] for _ in range(witness_cap)]
        for v in vs:
            new=_odd_masks(c^(z if v>>k&1 else 0) for k,c in enumerate(cols))
            if new in seen:continue
            if len(new)!=len(current) or any((v&p).bit_count()&1 for p in piv.values()):raise ArithmeticError('neutral kernel')
            seen.add(new);score=_energy(new);ranked.append((score,new,z,v))
    ranked.sort(reverse=True)
    out=[]
    for score,new,z,v in ranked[:beam]:
        if _odd_tensor(new)!=target:raise ArithmeticError('neutral independent verification')
        out.append(dict(masks=new,energy=score,difference=z,selection=v))
    return out,len(seen)-1


def escape_neutral(n,masks):
    base=_odd_masks(masks);candidates,census=neutral_candidates(n,base)
    best=dict(masks=base,t=len(base));trials=[]
    for c in candidates:
        r=optimize_collective(n,c['masks'],max_pairs=750)
        trials.append(dict(**c,optimized=r))
        if r['t']<best['t']:best=r
    if _odd_tensor(best['masks'])!=_odd_tensor(base):raise ArithmeticError('selected neutral replay')
    return dict(masks=best['masks'],t=best['t'],original_t=len(base),neutral_proposals=census,trials=trials)
