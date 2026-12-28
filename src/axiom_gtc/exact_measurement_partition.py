"""Exact bounded joint-measurement partition over verified circuit candidates.

Pareto DP enumerates disjoint compatible subsets, preserving setting count,
CX, total gates, max depth and sequential depth sum. It solves the finite
catalog problem, not globally minimal quantum circuit synthesis or shots.
"""
from functools import lru_cache
from .joint_observable_compiler import symplectic,plan_score

KEYS=("cx","total_gates","max_depth","depth_sum","settings")


def commuting_subsets(observables,*,max_observables=12):
    obs=tuple(tuple(p) for p in observables);n=len(obs)
    if type(max_observables) is not int or not 1<=max_observables<=16 or not 1<=n<=max_observables:
        raise ValueError("observable subset cap")
    if any(len(p)!=2 or any(type(v) is not int or v<0 for v in p) for p in obs):raise ValueError("Pauli labels")
    compatible=[0]*n
    for i,p in enumerate(obs):
        for j,q in enumerate(obs):
            if i!=j and not symplectic(p,q):compatible[i]|=1<<j
    valid=[0];valid_set={0}
    for mask in range(1,1<<n):
        bit=mask&-mask;i=bit.bit_length()-1;rest=mask^bit
        if rest in valid_set and rest&~compatible[i]==0:
            valid.append(mask);valid_set.add(mask)
    return tuple(valid[1:])

def _dominates(a,b):
    return all(a[k]<=b[k] for k in KEYS)

def _insert(front,new):
    if any(_dominates(old,new) for old in front):return front
    return [old for old in front if not _dominates(new,old)]+[new]

def _combine(group,tail,mask):
    return {"cx":group["cx"]+tail["cx"],
            "total_gates":group["total_gates"]+tail["total_gates"],
            "max_depth":max(group["max_depth"],tail["max_depth"]),
            "depth_sum":group["max_depth"]+tail["depth_sum"],
            "settings":1+tail["settings"],
            "groups":([i for i in range(mask.bit_length()) if mask>>i&1],)+tail["groups"],
            "routes":(group["route"],)+tail["routes"]}

def exact_partition(observables,catalog,*,max_settings,objective="cx",frontier_cap=8192,work_cap=5_000_000):
    """Minimum objective among all catalog partitions, or explicit refusal.

    Catalog maps compatible subset masks to complete independently verified
    single-setting circuit metric dicts. Omit unverified candidates.
    """
    obs=tuple(observables);n=len(obs);valid=set(commuting_subsets(obs))
    if type(max_settings) is not int or not 1<=max_settings<=n or type(frontier_cap) is not int or not 1<=frontier_cap<=100_000 or type(work_cap) is not int or not 1<=work_cap<=100_000_000:
        raise ValueError("partition budget")
    # Validate chosen score even on an empty/infeasible catalog.
    plan_score({k:0 for k in KEYS},objective)
    choices={}
    for mask,opts in catalog.items():
        if mask not in valid:raise ValueError("noncommuting or invalid group")
        front=[]
        for r in opts:
            if r.get("verified") is not True:continue
            if any(type(r.get(k)) is not int or r[k]<0 for k in ("cx","total_gates","max_depth","settings")) or r["settings"]!=1:
                raise ValueError("candidate counts")
            candidate={**r,"depth_sum":r["max_depth"]}
            front=_insert(front,candidate)
        if front:choices[mask]=front
    zero={**{k:0 for k in KEYS},"groups":(),"routes":()}
    work=0;max_front=0
    @lru_cache(None)
    def visit(remaining,limit):
        nonlocal work,max_front
        if not remaining:return (zero,)
        if limit==0:return ()
        anchor=remaining&-remaining
        front=[]
        part=remaining
        while part:
            if part&anchor and part in choices:
                for tail in visit(remaining^part,limit-1):
                    for op in choices[part]:
                        work+=1
                        if work>work_cap:raise OverflowError("partition transition cap")
                        front=_insert(front,_combine(op,tail,part))
                        if len(front)>frontier_cap:raise OverflowError("partition Pareto frontier cap")
            part=(part-1)&remaining
        max_front=max(max_front,len(front))
        return tuple(front)
    try:final=visit((1<<n)-1,max_settings)
    except OverflowError as e:return {"admitted":False,"reason":str(e),"transitions":work}
    if not final:return {"admitted":False,"reason":"no feasible verified partition","transitions":work}
    chosen=min(final,key=lambda a:plan_score(a,objective))
    return {"admitted":True,"best":chosen,"frontier":final,"transitions":work,
            "max_frontier":max_front,"verified_compatible_groups":len(choices),
            "all_compatible_groups":len(valid),"cached_subproblems":visit.cache_info().currsize}
