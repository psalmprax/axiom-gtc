"""Fixed low-cost structural front end and learned fallback at total node cap."""
import argparse,functools,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import stem_native_ranker as n
import stem_native_ranker_fresh as f
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_theorem_profiles as old

def cascade(rows,rank,first=12,cap=128,proofs=None):
    if not 0<first<cap:raise ValueError("invalid budgets")
    start=time.perf_counter();solved=nodes=cheap=0
    for goal in rows:
        term,a=c.rollout((),goal,first,old.heuristic)
        if term is None:
            term,b=c.rollout((),goal,cap-a,rank);nodes+=b
        else:cheap+=1
        nodes+=a
        if term is not None:
            assert t.check(goal,term);solved+=1
            if proofs is not None:proofs.append((goal,term))
    return {"cases":len(rows),"proved":solved,"nodes":nodes,"cheap_proved":cheap,"seconds":time.perf_counter()-start}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);parts=t.dataset();a1=c.fresh(parts);a2=c.fresh(parts,261266,a1);a3=c.fresh(parts,261268,a1+a2,True);a4=c.fresh(parts,261270,a1+a2+a3,True)
    prior=a1+a2+a3+a4;rows=c.fresh(parts,261272,prior,True)
    known={c.canonical_state((),x) for x in prior+[v[0] for k in ("train","validation","test") for v in parts[k]]}
    sig={c.canonical_state((),x) for x in rows};assert len(sig)==120 and not sig&known
    arms={"fixed":lambda:(old.heuristic,{}),"closure":lambda:(c.heuristic,{})}
    for seed in (261264,261265):
        for mode in ("hybrid","classical"):
            with np.load(n.ROOT/f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-{seed}.npz") as w:
                m=c.Model(mode,w["body.0.weight"].shape[1]);m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            native=n.NativeRanker(m,mode);arms[f"{mode}_{seed}"]=lambda native=native:f.lazy_rank(native)
    result={k:{"direct":[],"cascade":[]} for k in arms};proofs={}
    orig={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    def reset():
        for k,v in orig.items():setattr(c,k,v)
    for rep in range(5):
        ks=list(arms);ks=ks[rep%len(ks):]+ks[:rep%len(ks)]
        for k in ks:
            for policy in (("direct","cascade") if rep%2==0 else ("cascade","direct")):
                reset()
                if k!="fixed":
                    for z,v in orig.items():setattr(c,z,functools.lru_cache(maxsize=32768)(v))
                rank,stats=arms[k]();ps=[] if rep==0 else None
                r=c.panel(rows,rank,128,ps) if policy=="direct" else cascade(rows,rank,12,128,ps)
                r.update(stats);result[k][policy].append(r)
                if ps is not None:proofs[k+"_"+policy]={"heldout":ps}
    reset()
    summary={k:{p:{"runs":v,"median_seconds":statistics.median(r["seconds"] for r in v)} for p,v in z.items()} for k,z in result.items()}
    for k,z in summary.items():print(k,[(p,v["runs"][0]["proved"],v["runs"][0]["nodes"],v["runs"][0].get("cheap_proved"),round(v["median_seconds"],5)) for p,v in z.items()],flush=True)
    count=t.export_lean(proofs,a.lean_out)
    a.out.write_text(json.dumps({"scope":"Fifth alpha-disjoint synthetic panel, fixed 12-node structural front end; subtract all first-stage work from 128 total cap. Five interleaved cold repeats. Matched classical and hybrid compiled backends, no retraining.","alpha_distinct":len(sig),"alpha_overlap":len(sig&known),"fresh_sha256":hashlib.sha256(json.dumps(rows).encode()).hexdigest(),"results":summary,"lean_theorems_exported":count},indent=2)+"\n")
