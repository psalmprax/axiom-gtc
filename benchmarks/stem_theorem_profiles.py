"""Compare proof-search node budgets against stronger deterministic ordering."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import stem_theorem_search as t

def heuristic(ctx,g,acts):
    order={"exact":0,"false":1,"intro":2,"split":3,"expand":4,"derive":5,"apply":6,"cases":7,"left":8,"right":9}
    return sorted(acts,key=lambda a:order[a[0]])
def guarded(learned):
    # Safe/invertible rules keep deterministic priority. Neural score ranks only
    # non-invertible alternatives or same-tier choices, so it cannot hide exact.
    order={"exact":0,"false":1,"intro":2,"split":3,"expand":4,"derive":5}
    def rank(ctx,g,acts):
        predicted=learned(ctx,g,acts)
        priority={a:i for i,a in enumerate(predicted)}
        return sorted(acts,key=lambda a:(order.get(a[0],6),priority[a] if a[0] not in order else a[1]))
    return rank
def profile(rows,rank,proof_out=None):
    result={}
    for cap in (32,64,128):
        start=time.perf_counter();solved=0;nodes=0
        for f in rows:
            proof,trace,n=t.search(f,cap,rank);nodes+=n
            if proof is not None:
                assert t.check(f,proof);solved+=1
                if cap==128 and proof_out is not None:proof_out.append((f,proof))
        result[str(cap)]={"proved":solved,"cases":len(rows),"nodes":nodes,"seconds":time.perf_counter()-start}
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);data=t.dataset();rows=[q[0] for q in data["test"]]
    proofs={"structural":{"heldout":[]}}
    result={"scope":"Same heldout statements and depth cap, candidate node budgets32/64/128. Strong structural order puts invertible conjunction decomposition and implication-derived facts before arbitrary applications. Guarded ranking preserves exact and invertible-rule priority; learned scores only rank non-invertible alternatives. Cache reused across caps, timings exploratory, not isolated equal-time benchmarks.","fixed":profile(rows,None),"structural":profile(rows,heuristic,proofs["structural"]["heldout"]),"seeds":{}}
    for seed,arms in json.loads(a.receipt.read_text())["seeds"].items():
        result["seeds"][seed]={}
        for mode,run in arms.items():
            m=t.Ranker(mode)
            with np.load(run["checkpoint"]) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            m.eval();rank,_=t.scorer(m);key=f"guarded-{mode}-{seed}";proofs[key]={"heldout":[]}
            result["seeds"][seed][mode]={"pure_learned":profile(rows,rank),"guarded_learned":profile(rows,guarded(rank),proofs[key]["heldout"])}
    result["lean_theorems_exported"]=t.export_lean(proofs,a.lean_out)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
