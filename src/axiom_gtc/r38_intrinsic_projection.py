"""Globally optimize the choice of complement for intrinsic cubic projection.

Fix the flattening support L, and extend its basis in the factor span E.
Any linear projection E -> L that is the identity on L preserves T.
For defect d<=2, every collision or removal chooses a nonzero quotient
difference q and fixes the image of q. Any optimal projection has a
span D of such differences. Enumerate an independent basis of D from
observed differences (including against zero), then complete arbitrarily.
The chosen collision equivalences remain satisfied; merging extra groups
can never increase the odd count. This proves an optimum over all
projections for d<=2 if the bounded candidate census completes.
"""
from collections import defaultdict
from itertools import combinations,product
from .intrinsic_phase_rank import Coordinates,_basis,_odd_tensor
from .verified_tensor_pair_elimination import _odd_masks


def best_projection(n,masks,*,cap=200000):
    if type(n) is not int or not 1<=n<=256 or not 1<=cap<=2_000_000:raise ValueError('scope')
    masks=tuple(masks)
    if len(masks)>256 or any(type(x) is not int or not 0<=x<1<<n for x in masks):raise ValueError('mask or work cap')
    m=_odd_masks(masks);target=_odd_tensor(m);support=_basis(t[2] for t in target);rank=len(support)
    ext=list(support)
    for x in m:
        if len(_basis(ext+[x]))>len(ext):ext.append(x)
    d=len(ext)-rank
    if not d:return dict(masks=m,t=len(m),rank=rank,defect=0,exact=True,checked=1,canonical_t=len(m))
    if d>2:return dict(masks=m,t=len(m),rank=rank,defect=d,exact=False,checked=0,reason='defect > 2')
    c=Coordinates(ext);low=(1<<rank)-1
    parts=tuple((u&low,u>>rank) for u in (c.project(x,require_member=True) for x in m))
    choices=defaultdict(set)
    for (a,q),(b,r) in combinations(parts+((0,0),),2):
        if q!=r:choices[q^r].add(a^b)
    def evaluate(images):
        chart=[0,images[0]] if d==1 else [0,images[0],images[1],images[0]^images[1]]
        return _odd_masks(a^chart[q] for a,q in parts)
    canonical=evaluate((0,)*d);best=canonical;best_images=(0,)*d;seen={best_images};exact=True
    def admit(images):
        nonlocal best,best_images,exact
        if images in seen:return
        if len(seen)>=cap:exact=False;return
        seen.add(images);r=evaluate(images)
        if len(r)<len(best):best=r;best_images=images
    for q in sorted(choices):
        for a in sorted(choices[q]):
            if d==1:admit((a,))
            elif q==1:admit((a,0))
            else:admit((0,a))
    if d==2:
        for q,r in combinations(sorted(choices),2):
            for a,b in product(sorted(choices[q]),sorted(choices[r])):
                if not exact:break
                if q==1 and r==2:images=(a,b)
                elif q==1 and r==3:images=(a,a^b)
                elif q==2 and r==3:images=(a^b,a)
                else:raise ArithmeticError('quotient basis')
                admit(images)
    lifted=tuple(sorted(c.lift(x) for x in best))
    if _odd_tensor(lifted)!=target:raise ArithmeticError('independent projection certificate')
    return dict(masks=lifted,t=len(lifted),rank=rank,defect=d,exact=exact,checked=len(seen),canonical_t=len(canonical),images=best_images,support=support,extension=tuple(ext))
