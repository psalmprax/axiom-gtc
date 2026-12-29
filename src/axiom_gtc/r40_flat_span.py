"""Weighted exact binary codeword search in bounded 4-flat spans.

A sum (XOR) of zero cubic signatures remains a zero signature. Encode
observed odd-parity occupancy and candidate four-flats as bitsets over
their union. A candidate span word v improves T by 2|S∩v|-|v|.
Search each selected rank-limited subspace exactly via Gray enumeration,
including three or more joint flips that can defeat a two-flat local
minimum. Cluster selection is heuristic, no global minimum claim.
"""
from collections import Counter,defaultdict
from itertools import combinations
from .r38_affine_flat import _directions
from .r39_joint_flat import joint_search
from .verified_tensor_pair_elimination import _odd_masks
from .intrinsic_phase_rank import _odd_tensor


def _faces(points,u,v,keep=12):
    plane=(0,u,v,u^v)
    def rep(x):return min(x^a for a in plane)
    weights=Counter(rep(x) for x in points);weights.setdefault(0,0);keys=sorted(weights)
    def wt(k):return 2*weights.get(k,0)-4+(k==0)
    groups=defaultdict(list)
    for a,b in combinations(keys,2):groups[a^b].append((wt(a)+wt(b),a,b))
    ordered=sorted(keys,key=lambda k:(-wt(k),k));found={}
    for d,g in groups.items():
        g.sort(reverse=True);top=g[:6];singles=[]
        for c in ordered:
            e=c^d
            if e not in weights:
                singles.append((wt(c)+wt(e),c,e))
                if len(singles)>=3:break
        pairs=list(combinations(top,2))+[(a,b) for a in top for b in singles]
        for (s,a,b),(t,c,e) in pairs:
            if s+t< -8:continue
            if len({a,b,c,e})!=4:raise ArithmeticError('quotient faces')
            flat=tuple(sorted(x^p for x in (a,b,c,e) for p in plane if x^p));found[flat]=s+t
    return tuple(sorted(found.items(),key=lambda kv:(-kv[1],kv[0]))[:keep])


def _insert(v,piv):
    while v:
        k=v.bit_length()-1
        if k not in piv:piv[k]=v;return True
        v^=piv[k]
    return False


def span_maximum(s,gens,rank_cap=14):
    piv={};basis=[]
    for i,v in enumerate(gens):
        if _insert(v,piv):basis.append((i,v))
        if len(basis)>rank_cap:raise ValueError('rank cap')
    best=0;word=0;choice=0;current=0;previous=0
    for i in range(1,1<<len(basis)):
        g=i^(i>>1);j=(g^previous).bit_length()-1;current^=basis[j][1];previous=g
        gain=2*(s&current).bit_count()-current.bit_count()
        if gain>best:best,word,choice=gain,current,g
    ids=tuple(basis[j][0] for j in range(len(basis)) if choice>>j&1)
    return best,word,ids,len(basis)


def _cluster(s,words,gains,seed,rank_cap):
    selected=[];piv={};avail=set(range(len(words)));union=0
    first=seed
    while avail and len(selected)<rank_cap:
        # Positive interaction from overlap on absent points, against the
        # union of chosen generators; exact objective evaluated only later.
        def score(i):
            common=words[i]&union
            return (gains[i]+2*common.bit_count()-4*(s&common).bit_count(),gains[i],-i)
        i=first if not selected else max(avail,key=score);avail.remove(i)
        if not _insert(words[i],piv):continue
        selected.append(i);union|=words[i]
    return selected


def optimize_flat_span(n,masks,*,direction_cap=64,per_direction=12,clusters=8,rank_cap=14,max_rounds=2):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if not 1<=direction_cap<=64 or not 1<=per_direction<=12 or not 1<=clusters<=8 or not 1<=rank_cap<=14 or not 1<=max_rounds<=4:raise ValueError('budget')
    masks=tuple(masks)
    if len(masks)>160 or any(type(x) is not int or not 0<=x<1<<n for x in masks):raise ValueError('bounded masks')
    current=_odd_masks(masks);target=_odd_tensor(current);events=[];rounds=[]
    for _ in range(max_rounds):
        found={}
        for u,v in _directions(current,direction_cap):
            for f,g in _faces(current,u,v,per_direction):found[f]=g
        flats=tuple(sorted(found,key=lambda f:(-found[f],f)));sset=set(current)
        if not flats:rounds.append(dict(flats=0,clusters=0,gain=0));break
        universe=tuple(sorted(sset.union(*(set(f) for f in flats))));ix={x:i for i,x in enumerate(universe)}
        def encode(a):return sum(1<<ix[x] for x in a)
        s=encode(current);words=[encode(f) for f in flats];gains=[2*(s&w).bit_count()-w.bit_count() for w in words]
        assert all(g==found[f] for f,g in zip(flats,gains))
        # Independent exact single/pair scan on this library, followed by
        # exhaustive span searches; pairs retained even if cluster misses.
        best=0;win=0;ids=()
        for i,g in enumerate(gains):
            if g>best:best,win,ids=g,words[i],(i,)
        for i,j in combinations(range(len(words)),2):
            if gains[i]+gains[j]+16<=best:continue
            w=words[i]^words[j];g=2*(s&w).bit_count()-w.bit_count()
            if g>best:best,win,ids=g,w,(i,j)
        pair_best=best;states=0
        # Deterministic diverse seeds: first four and quartile positions.
        seeds=list(dict.fromkeys(list(range(min(4,len(words))))+[len(words)*j//4 for j in range(4)]))[:clusters]
        for seed in seeds:
            cl=_cluster(s,words,gains,seed,rank_cap);g,w,local,r=span_maximum(s,[words[i] for i in cl],rank_cap);states+=1<<r
            if g>best:best,win,ids=g,w,tuple(cl[i] for i in local)
        rounds.append(dict(flats=len(flats),clusters=len(seeds),states=states,pair_best=pair_best,gain=best))
        if not best:break
        used=tuple(flats[i] for i in ids);move={universe[i] for i in range(len(universe)) if win>>i&1}
        new=tuple(sorted(sset^move))
        if any(_odd_tensor(f) for f in used) or _odd_tensor(new)!=target or len(current)-len(new)!=best:raise ArithmeticError('independent span signature')
        events.append(dict(before=len(current),after=len(new),flat_count=len(used),individual_gains=[found[f] for f in used],flats=used,gain=best,pair_best=pair_best));current=new
    return dict(masks=current,t=len(current),original_t=len(_odd_masks(masks)),moves=events,rounds=rounds)
