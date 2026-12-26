"""Exploit invariant features to reuse scores across mathematically equivalent candidates."""
import argparse,functools,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import stem_cost_ranker as c
import stem_theorem_search as t

def cached_scorer(m):
    m.eval();cache={};calls=0;computed=0;hits=0
    @torch.no_grad()
    def rank(ctx,g,aa):
        nonlocal calls,computed,hits
        if len(aa)<2:return aa
        keys=[tuple(c.features(ctx,g,a)) for a in aa]
        missing=list(dict.fromkeys(k for k in keys if k not in cache))
        if missing:
            score=m(torch.tensor(missing,dtype=torch.float32)).tolist();cache.update(zip(missing,score));calls+=1;computed+=len(missing)
        hits+=len(keys)-len(missing)
        return [aa[i] for i in sorted(range(len(aa)),key=lambda i:(c.tier(aa[i]),-cache[keys[i]]))]
    return rank,lambda:{"model_calls":calls,"candidate_scores_computed":computed,"candidate_cache_hits":hits,"unique_feature_vectors":len(cache)}

def run(m,rows):
    # Both arms have memoized structural primitives; only score reuse differs.
    originals={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    def setup():
        for k,fn in originals.items():setattr(c,k,functools.lru_cache(maxsize=32768)(fn))
    def reset():
        for k,fn in originals.items():setattr(c,k,fn)
    res={"state_cache":[],"feature_cache":[]}
    try:
        for i in range(3):
            for name in (("state_cache","feature_cache") if i%2==0 else ("feature_cache","state_cache")):
                setup()
                if name=="state_cache":
                    rank,storage=c.scorer(m,True);stats=lambda:{"model_calls":len(storage),"candidate_scores_computed":sum(len(k[2]) for k in storage)}
                else:rank,stats=cached_scorer(m)
                r=c.panel(rows,rank,128);r.update(stats());res[name].append(r);reset()
    finally:reset()
    return {k:{"runs":v,"median_seconds":statistics.median(r["seconds"] for r in v)} for k,v in res.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);r=json.loads(a.receipt.read_text());parts=t.dataset();rows=c.fresh(parts,261266,c.fresh(parts))
    result={"scope":"Feature-vector score cache, no changed weights or theorem oracle. Both arms share structural memoization, alternate timing order, cold each run. Test panel same as canonical ranker; exploratory runtime optimization, not equal training cost.","seeds":{}}
    for seed,arms in r["seeds"].items():
        result["seeds"][seed]={}
        for mode,v in arms.items():
            m=c.Model(mode,r["feature_dims"])
            with np.load(v["checkpoint"]) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            result["seeds"][seed][mode]=run(m,rows)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
