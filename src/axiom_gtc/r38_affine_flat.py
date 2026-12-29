"""Find 4-flat zero cubic signatures using a 2D quotient geometry.

Every monomial of degree at most three sums to zero over an affine
four-dimensional binary flat. Flipping the full flat in the odd-parity
set preserves the tensor exactly. Find dense flats by enumerating the
2D directions with the most occupied triples, then exactly finding the
best quotient 2D face within each searched direction.
"""
from collections import Counter,defaultdict
from itertools import combinations
from .intrinsic_phase_rank import _odd_tensor
from .verified_tensor_pair_elimination import _odd_masks


def _directions(points,cap):
    counts=Counter()
    for a,b,c in combinations(points,3):
        x,y=a^b,a^c
        u,v,w=sorted((x,y,x^y))
        counts[u,v]+=1
    return sorted(counts,key=lambda k:(-counts[k],k))[:cap]


def _face(points,u,v):
    # Coset representative is min of 4; quotient group XOR of such reps
    # is itself the representative because min selects zero pivot bits.
    plane=(0,u,v,u^v)
    def rep(x):return min(x^a for a in plane)
    weights=Counter(rep(x) for x in points)
    # point zero not an odd coefficient; its presence in a candidate costs 0.
    weights.setdefault(0,0)
    keys=sorted(weights)
    def wt(k):return 2*weights.get(k,0)-4+(k==0)
    # An improving 4-flat must contain >=3 occupied cosets, except if
    # zero is included: then two full cosets also suffice. We include the
    # zero coset explicitly even when it contains no input mask. At least one
    # quotient difference d has a pair of occupied cosets. Candidate
    # planes are exactly two distinct pairs with the same d.
    groups=defaultdict(list)
    for a,b in combinations(keys,2):
        groups[a^b].append((wt(a)+wt(b),a,b))
    best=None
    ordered=sorted(keys,key=lambda k:(-wt(k),k))
    for d,g in groups.items():
        g.sort(reverse=True)
        s,a,b=g[0]
        if len(g)>1: options=[g[1]]
        else:options=[]
        for c in ordered:
            e=c^d
            if e not in weights:
                options.append((wt(c)+wt(e),c,e));break
        if not options:continue
        t,c,e=max(options)
        if s+t>0 and (best is None or s+t>best[0]):
            best=s+t,tuple(sorted(x^p for x in (a,b,c,e) for p in plane))
    return best


def optimize_flats(n,masks,*,direction_cap=64,max_rounds=8):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if not 1<=direction_cap<=512 or not 1<=max_rounds<=32:raise ValueError('budget')
    masks=tuple(masks)
    if len(masks)>160 or any(type(x) is not int or not 0<=x<1<<n for x in masks):raise ValueError('mask or work cap')
    current=_odd_masks(masks);target=_odd_tensor(current);events=[];attempts=0
    for _ in range(max_rounds):
        best=None
        for u,v in _directions(current,direction_cap):
            r=_face(current,u,v);attempts+=1
            if r is not None and (best is None or r[0]>best[0]):best=r
        if best is None:break
        gain,flat=best;f=set(flat)-{0};new=tuple(sorted(set(current)^f))
        if len(flat)!=16 or len(set(flat))!=16 or len(current)-len(new)!=gain or _odd_tensor(new)!=target or _odd_tensor(tuple(f)):
            raise ArithmeticError('4-flat independent replay')
        events.append(dict(gain=gain,flat=flat,before=len(current),after=len(new)));current=new
    return dict(masks=current,t=len(current),original_t=len(_odd_masks(masks)),attempted_directions=attempts,moves=events)
