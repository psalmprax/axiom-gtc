"""Simultaneous parity annihilation as a projected binary linear code.

For a fixed nonzero translation z, pairing all x with x+z partitions
columns into disjoint pairs, plus singleton columns. Adding a zero column
allows a single removal when the pair includes zero. A valid selection v
annihilates the degree <=2 constraints after aligning z. Pair collisions
occur iff v_i xor v_j=1. Thus the collective objective is the weighted
maximum Hamming weight word in the image of the constraint nullspace under
the pair-incidence map. All collisions are independent and additive.
This module searches that image, not one witness at a time.
"""
from collections import defaultdict
from .verified_tensor_pair_elimination import _constraints,_dual,_odd_masks
from .intrinsic_phase_rank import _odd_tensor


def _projection_basis(piv, pairs, m):
    """Row echelon basis of image, with exact preimage witnesses."""
    q={}
    for f in range(m):
        if f in piv: continue
        v=_dual(piv,f)
        s=sum((((v>>i)^(v>>j))&1)<<k for k,(i,j) in enumerate(pairs))
        while s:
            j=s.bit_length()-1
            if j not in q:
                q[j]=s,v
                break
            a,b=q[j];s^=a;v^=b
    return tuple(q[k] for k in sorted(q))


def _maximum(basis,pairs,zero,exact_rank):
    # A zero-containing pair removes 1 T, every other pair 2 T.
    special=penalty=0
    for k,(i,j) in enumerate(pairs):
        if j==zero+1:penalty|=1<<k
        elif zero in (i,j):special|=1<<k
    def score(s):return 2*s.bit_count()-(s&special).bit_count()-3*(s&penalty).bit_count()
    best=(0,0,0)
    if len(basis)<=exact_rank:
        s=v=old=0
        for k in range(1,1<<len(basis)):
            gray=k^(k>>1);j=(gray^old).bit_length()-1;old=gray
            a,b=basis[j];s^=a;v^=b
            w=score(s)
            if w>best[0]:best=w,s,v
        return (*best,True)
    # Bounded deterministic ascent on image; no exact-max claim in this branch.
    for seed in range(min(len(basis)+1,17)):
        s,v=(0,0) if seed==0 else basis[seed-1]
        for _ in range(4):
            changed=False
            for a,b in basis:
                if score(s^a)>score(s):s^=a;v^=b;changed=True
            if not changed:break
        if score(s)>best[0]:best=score(s),s,v
    return (*best,False)


def optimize_collective(n,masks,*,max_pairs=1500,max_rounds=12,exact_rank=16,lookahead=2):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if not (1<=max_pairs<=200000 and 1<=max_rounds<=128 and 0<=exact_rank<=20 and 1<=lookahead<=128):raise ValueError('budget')
    masks=tuple(masks)
    if len(masks)>256 or any(type(x) is not int or not 0<=x<1<<n for x in masks):raise ValueError('mask or work cap')
    current=_odd_masks(masks);target=_odd_tensor(current);attempts=exacts=0;events=[]
    for _ in range(max_rounds):
        cols=list(current)+[0];m=len(cols);rows=[sum(1<<j for j,x in enumerate(cols) if x>>i&1) for i in range(n)]
        groups=defaultdict(list)
        for i,a in enumerate(cols):
            for j in range(i+1,m):groups[a^cols[j]].append((i,j))
        best=None;after=0
        for z,pairs in sorted(groups.items(),key=lambda z:(-len(z[1]),z[0].bit_count(),z[0])):
            if attempts>=max_pairs:break
            attempts+=1
            if best is not None and 2*len(pairs)<=best[0]:break
            piv=_constraints(rows,z,m)
            if len(piv)<m:
                objective_pairs=pairs if any(m-1 in p for p in pairs) else pairs+[(m-1,m)]
                basis=_projection_basis(piv,objective_pairs,m)
                score,s,v,exact=_maximum(basis,objective_pairs,m-1,exact_rank);exacts+=exact
                if score and (best is None or score>best[0]):
                    if any((v&p).bit_count()&1 for p in piv.values()):raise ArithmeticError('nullspace replay')
                    candidate=_odd_masks(c^(z if v>>k&1 else 0) for k,c in enumerate(cols))
                    if len(current)-len(candidate)!=score or _odd_tensor(candidate)!=target:raise ArithmeticError('independent collective syndrome')
                    best=score,candidate,dict(difference=z,selection=v,pair_syndrome=s,image_rank=len(basis),exact_direction=exact,before=len(current),after=len(candidate),pairs=len(pairs))
            if best is not None:
                after+=1
                if after>=lookahead:break
        if best is None:break
        _,current,record=best;events.append(record)
        if attempts>=max_pairs:break
    return dict(masks=current,t=len(current),original_t=len(_odd_masks(masks)),attempted_differences=attempts,exact_direction_searches=exacts,budget_hit=attempts>=max_pairs,moves=events)
