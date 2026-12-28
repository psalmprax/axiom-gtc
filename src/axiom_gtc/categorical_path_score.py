"""Score a candidate detector-column path under mutually exclusive locations."""
from collections import defaultdict
from functools import lru_cache
import math

class CategoricalPathScore:
    def __init__(self,locations,keys,cap=100000):
        by=defaultdict(list)
        for i,alts in enumerate(locations):
            total=sum(alts.values())
            if not 0<=total<1:raise ValueError("categorical location")
            for key,p in alts.items():
                if p:by[key].append((i,p/(1-total)))
        self.options=tuple(tuple(by[k]) for k in keys)
        self.cap=cap

    def score(self,indices):
        # Connected components of chosen signatures sharing locations.
        choices=[self.options[int(i)] for i in indices]
        if not choices:return 0.,True
        if any(not c for c in choices):return -math.inf,True
        owners=defaultdict(list)
        for i,c in enumerate(choices):
            for l,w in c:owners[l].append(i)
        parent=list(range(len(choices)))
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        for ids in owners.values():
            for i in ids[1:]:parent[find(i)]=find(ids[0])
        comps=defaultdict(list)
        for i in range(len(choices)):comps[find(i)].append(i)
        result=0.;visits=0
        for ids in comps.values():
            if len(ids)==1:
                result+=math.log(sum(w for l,w in choices[ids[0]]));continue
            groups=sorted((choices[i] for i in ids),key=len)
            local={l:i for i,l in enumerate(sorted(set(l for c in groups for l,w in c)))}
            groups=[tuple((1<<local[l],w) for l,w in c) for c in groups]
            @lru_cache(maxsize=None)
            def dfs(i,used):
                nonlocal visits
                visits+=1
                if visits>self.cap:raise OverflowError
                if i==len(groups):return 1.
                return sum(w*dfs(i+1,used|l) for l,w in groups[i] if not used&l)
            try:value=dfs(0,0)
            except OverflowError:return sum(math.log(sum(w for l,w in c)) for c in choices),False
            if value<=0:return -math.inf,True
            result+=math.log(value)
        return result,True
