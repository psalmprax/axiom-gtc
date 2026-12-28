"""Bounded detector-path improvement using exact XOR substitutions.

Each proposed path preserves the observed detector syndrome by construction.
The objective is approximate independent-column log likelihood, not an
exact categorical posterior. A bounded cache of low-cost equal-syndrome
pairs avoids materializing all O(m²) pairs. No new code/QEC threshold claim.
"""
from functools import lru_cache
import itertools,math
from collections import defaultdict

class ParityPathRefiner:
    def __init__(self,keys,cost,*,replacement_cap=6,cache_size=4096):
        self.keys=tuple(tuple(k) for k in keys);self.cost=tuple(map(float,cost))
        if not 1<=len(self.keys)<=100_000 or len(self.keys)!=len(self.cost) or any(len(k)!=2 or any(type(v) is not int or v<0 for v in k) or k[0]<=0 or not math.isfinite(c) or c<0 for k,c in zip(self.keys,self.cost)) or not 1<=replacement_cap<=32 or not 1<=cache_size<=65536:raise ValueError("refiner domain")
        self.replacement_cap=replacement_cap
        self.by_det=defaultdict(list)
        for i,(d,l) in enumerate(self.keys):self.by_det[d].append(i)
        for d in self.by_det:self.by_det[d].sort(key=lambda i:(self.cost[i],i))
        self.sorted_indices=tuple(sorted(range(len(self.keys)),key=lambda i:(self.cost[i],i)))
        self.options=lru_cache(maxsize=cache_size)(self._options)
    def score(self,path):return math.fsum(self.cost[i] for i in path)
    def syndrome(self,path):
        v=0
        for i in path:v^=self.keys[i][0]
        return v
    def logical(self,path):
        v=0
        for i in path:v^=self.keys[i][1]
        return v
    def _options(self,d):
        by_log={}
        # Keep distinct logical labels as well as a few globally cheap paths.
        found=[]
        def offer(path):
            score=self.score(path);l=self.logical(path)
            row=(score,tuple(sorted(path)))
            if l not in by_log or row<by_log[l]:by_log[l]=row
            found.append(row)
        if not d:offer(())
        for i in self.by_det.get(d,())[:self.replacement_cap]:offer((i,))
        for i in self.sorted_indices:
            other=d^self.keys[i][0]
            for j in self.by_det.get(other,())[:2]:
                if j<=i:continue
                offer((i,j))
        best=sorted(set(found))[:self.replacement_cap]
        # Include low-cost distinct logical alternatives but cap total.
        best=sorted(set(best+sorted(by_log.values())[:self.replacement_cap]))[:2*self.replacement_cap]
        return tuple(path for _,path in best)
    def refine(self,seeds,syndrome,*,beam=8,iterations=2,max_path=32,slack=2.5):
        if not 1<=beam<=32 or not 0<=iterations<=4 or not 1<=max_path<=64 or not 0<=slack<=10.:raise ValueError("refine budget")
        pool=set()
        for seed in seeds:
            p=tuple(sorted(set(seed)))
            if any(type(i) is not int or not 0<=i<len(self.keys) for i in p) or self.syndrome(p)!=syndrome:raise ValueError("invalid seed")
            pool.add(p)
        if not pool:return {"paths":(),"checks":0}
        checks=0
        for _ in range(iterations):
            ordered=sorted(pool,key=lambda p:(self.score(p),p));cap=self.score(ordered[0])+slack
            front=ordered[:beam];new=set(front)
            for path in front:
                if len(path)>max_path:continue
                pset=set(path)
                for rem in itertools.chain(((i,) for i in path),itertools.combinations(path,2)):
                    d=self.syndrome(rem)
                    for sub in self.options(d):
                        checks+=1;q=tuple(sorted(pset.symmetric_difference(rem).symmetric_difference(sub)))
                        if self.score(q)<=cap:
                            if self.syndrome(q)!=syndrome:raise ArithmeticError("parity substitution invariant")
                            new.add(q)
            pool=set(sorted(new,key=lambda p:(self.score(p),p))[:beam])
            if pool==set(front):break
        return {"paths":tuple(sorted(pool,key=lambda p:(self.score(p),p))),"checks":checks,"cache":self.options.cache_info()._asdict()}
