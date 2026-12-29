"""Joint zero-signature flips on the binary affine 4-flat manifold.

If F and G are zero cubic signatures (each 4-flat has this property),
F xor G is also zero. Let S be the occupied odd parities (zero omitted).
Their joint gain is
g(F xor G)=g(F)+g(G)+2|F∩G|-4|S∩F∩G|.
Overlaps on *absent* coordinates permit escape from a one-flat local
minimum. This code searches an explicit bounded library then exactly
enumerates its singles and unordered pairs; no global-optimum claim.
"""
from collections import Counter,defaultdict
from itertools import combinations
from .r38_affine_flat import _directions
from .verified_tensor_pair_elimination import _odd_masks
from .intrinsic_phase_rank import _odd_tensor


def _faces(points,u,v,keep=8):
    plane=(0,u,v,u^v)
    def rep(x):return min(x^a for a in plane)
    weights=Counter(rep(x) for x in points);weights.setdefault(0,0)
    keys=sorted(weights)
    def wt(k):return 2*weights.get(k,0)-4+(k==0)
    groups=defaultdict(list)
    for a,b in combinations(keys,2):groups[a^b].append((wt(a)+wt(b),a,b))
    # Candidate generation bounded explicitly to strong pairs for each
    # quotient difference, plus single occupied cosets paired to absent.
    ordered=sorted(keys,key=lambda k:(-wt(k),k));found={}
    for d,g in groups.items():
        g.sort(reverse=True);top=g[:4];singles=[]
        for c in ordered:
            e=c^d
            if e not in weights:
                singles.append((wt(c)+wt(e),c,e))
                if len(singles)>=2:break
        pairs=list(combinations(top,2))+[(a,b) for a in top for b in singles]
        for (s,a,b),(t,c,e) in pairs:
            if s+t< -4:continue
            if len({a,b,c,e})!=4:raise ArithmeticError('quotient faces not disjoint')
            flat=tuple(sorted(x^p for x in (a,b,c,e) for p in plane if x^p))
            found[flat]=s+t
    return tuple(sorted(found.items(),key=lambda kv:(-kv[1],kv[0]))[:keep])


def _gain(points,flat):
    return 2*len(points&flat)-len(flat)


def joint_search(points,flats):
    """Exhaustively score every single and unordered pair in fixed library."""
    s=set(points);fs=[set(f) for f in flats];g=[_gain(s,f) for f in fs]
    best=(0,());checked=0
    for i,score in enumerate(g):
        if score>best[0]:best=score,(i,)
    for i,j in combinations(range(len(fs)),2):
        checked+=1
        # The largest possible overlap of distinct 4-flats is 8.
        if g[i]+g[j]+16<=best[0]:continue
        common=fs[i]&fs[j];value=g[i]+g[j]+2*len(common)-4*len(s&common)
        if value>best[0]:best=value,(i,j)
    gain,ids=best;move=set()
    for i in ids:move^=fs[i]
    if _gain(s,move)!=gain:raise ArithmeticError('joint gain identity')
    return gain,ids,move,checked


def optimize_joint_flats(n,masks,*,direction_cap=64,per_direction=8,max_rounds=2):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if not 1<=direction_cap<=64 or not 1<=per_direction<=8 or not 1<=max_rounds<=8:raise ValueError('search budget')
    masks=tuple(masks)
    if len(masks)>160 or any(type(x) is not int or not 0<=x<1<<n for x in masks):raise ValueError('bounded masks')
    current=_odd_masks(masks);target=_odd_tensor(current);events=[];rounds=[]
    for _ in range(max_rounds):
        found={}
        for u,v in _directions(current,direction_cap):
            for f,g in _faces(current,u,v,per_direction):
                if _gain(set(current),set(f))!=g:raise ArithmeticError('candidate flat gain')
                found[f]=g
        flats=tuple(sorted(found,key=lambda f:(-found[f],f)));gain,ids,move,pairs=joint_search(current,flats)
        rounds.append(dict(flats=len(flats),pairs=pairs,gain=gain))
        if not gain:break
        used=tuple(flats[i] for i in ids);new=tuple(sorted(set(current)^move))
        if any(_odd_tensor(f) for f in used) or _odd_tensor(new)!=target or len(current)-len(new)!=gain:raise ArithmeticError('independent phase moment replay')
        events.append(dict(before=len(current),after=len(new),individual_gains=[found[f] for f in used],flats=used,gain=gain))
        current=new
    return dict(masks=current,t=len(current),original_t=len(_odd_masks(masks)),moves=events,rounds=rounds)
