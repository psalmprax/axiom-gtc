"""Fresh fourth alpha-disjoint panel, cold paired timing and lazy action ranking."""
import argparse,functools,hashlib,itertools,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import stem_native_ranker as n
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_theorem_profiles as old

def lazy_rank(eval_fn):
    cache={};stats={"calls":0,"scores":0}
    def rank(ctx,g,aa):
        aa=sorted(aa,key=c.tier)
        for tier,grp in itertools.groupby(aa,key=c.tier):
            group=tuple(grp)
            if tier==0 or len(group)==1:
                yield from group;continue
            key=(ctx,g,group)
            if key not in cache:
                s=eval_fn([c.features(ctx,g,a) for a in group]);stats["calls"]+=1;stats["scores"]+=len(group)
                cache[key]=tuple(a for _,a in sorted(zip(s,group),key=lambda v:-v[0]))
            yield from cache[key]
    return rank,stats

def run_panel(rows,models,proofs):
    arms={"structural":lambda:(old.heuristic,{}),"closure_heuristic":lambda:(c.heuristic,{})}
    for key,m,jit in models:
        @torch.no_grad()
        def ev(x,m=m):return m(torch.tensor(x,dtype=torch.float32)).numpy()
        arms[key+"_torch"]=lambda ev=ev:n.scorer(ev)
        arms[key+"_native"]=lambda jit=jit:n.scorer(jit)
        arms[key+"_lazy"]=lambda jit=jit:lazy_rank(jit)
    results={k:[] for k in arms}
    originals={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    def reset():
        for k,v in originals.items():setattr(c,k,v)
    for rep in range(5):
        keys=list(arms);keys=keys[rep%len(keys):]+keys[:rep%len(keys)]
        if rep%2:keys.reverse()
        for key in keys:
            reset()
            if key!="structural":
                for k,v in originals.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
            rank,stats=arms[key]();terms=[] if rep==0 else None
            r=c.panel(rows,rank,128,terms);r.update(stats);results[key].append(r)
            if terms is not None:proofs[key]={"heldout":terms}
    reset()
    return {k:{"runs":v,"median_seconds":statistics.median(r["seconds"] for r in v)} for k,v in results.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts=t.dataset();f1=c.fresh(parts);f2=c.fresh(parts,261266,f1);f3=c.fresh(parts,261268,f1+f2,True)
    prior=f1+f2+f3;f4=c.fresh(parts,261270,prior,True)
    sig={c.canonical_state((),f) for f in f4}
    known={c.canonical_state((),f) for f in prior+[v[0] for k in ("train","validation","test") for v in parts[k]]}
    assert len(sig)==120 and not sig&known
    models=[]
    for seed in (261264,261265):
        for mode in ("hybrid","classical"):
            path=n.ROOT/f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-{seed}.npz"
            with np.load(path) as arrays:
                m=c.Model(mode,arrays["body.0.weight"].shape[1]);m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            m.eval();models.append((f"{mode}_{seed}",m,n.NativeRanker(m,mode)))
    res={"scope":"Fourth fresh synthetic constructive formula panel alpha-disjoint from training, validation and all prior panels; no retraining. Five cold interleaved timing repeats, same 128-node cap. Both native modes use identical structural memoization and lazy tier evaluation.","alpha_distinct":len(sig),"alpha_overlap":len(sig&known),"fresh_sha256":hashlib.sha256(json.dumps(f4).encode()).hexdigest(),"results":{}}
    proofs={}
    for label,rows in (("strict",f3),("fresh",f4)):
        ps={};res["results"][label]=run_panel(rows,models,ps)
        for k,v in ps.items():proofs[label+"_"+k]=v
        print(label,[(k,v["runs"][0]["proved"],v["runs"][0]["nodes"],round(v["median_seconds"],4),v["runs"][0].get("scores")) for k,v in res["results"][label].items()],flush=True)
    res["lean_theorems_exported"]=t.export_lean(proofs,a.lean_out)
    a.out.write_text(json.dumps(res,indent=2)+"\n")
