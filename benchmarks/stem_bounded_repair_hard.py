"""Follow-up fixed repair experiment using difficult, previously disclosed proofs.

Selection uses prior disclosed panels only. Separate new 120-root evaluation;
no promotion or modification of the immutable checker or editor.
"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
import stem_bounded_weight_repair as r
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_independent_panel as ind
import stem_verified_memory as mem
import stem_verified_memory_benchmark as mb

def run(out,lean):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts=t.dataset();prior=[];panels=[]
    for i,seed in enumerate((261264,261266,261268,261270,261272)):
        p=c.fresh(parts,seed,prior,i>=2);prior+=p;panels.append(p)
    trainrows=parts["train"];train_groups,seen,_=c.labels(trainrows,canonical=True)
    anchor_pairs=c.pairs(train_groups)
    # Development panel was previously benchmarked, but has never been used
    # to select these edits. Hard diagnosis roots come from disjoint first panels.
    diagnostic_keys={c.canonical_state((),g) for g in panels[0]+panels[1]};dev=[g for g in panels[3]+panels[4] if c.canonical_state((),g) not in diagnostic_keys];preserve=[v[0] for k in ("train","validation") for v in parts[k]]
    report={"scope":"Fixed offline follow-up; old disclosed panels used for diagnosis and development; fresh panel excluded from selection; not autonomous weight evolution","cap":16,"arms":{}}
    models={}
    for mode in ("hybrid","classical"):
        for seed in r.SEEDS:
            key=f"{mode}_{seed}";base,sha=r.load(mode,seed)
            ds=r.scored(base,mode,dev,16);pr=r.scored(base,mode,preserve,32)
            hard=[]
            diag_panel=r.scored(base,mode,panels[0]+panels[1],16)
            for g,ok,nn in zip(panels[0]+panels[1],diag_panel["solved"],diag_panel["row_nodes"]):
                if not ok or nn>=13:
                    proof,trace,_=t.search(g,2048)
                    if proof is not None:hard.append((g,0,proof,trace))
            groups,_,meta=c.labels(hard,seen,canonical=True)
            pairs=c.pairs(groups)
            if not pairs:raise ValueError("empty hard diagnosis")
            # Equal fixed anchor and hard-loss weighting by pair count rather than
            # allowing the larger corpus to swamp the repair signal.
            rng=np.random.default_rng(seed)
            chosen=[anchor_pairs[int(i)] for i in rng.choice(len(anchor_pairs),size=len(pairs),replace=len(pairs)>len(anchor_pairs))]
            grad,fail,loss=r.direction(base,c.tensors(pairs+chosen))
            archive=[];choices=[]
            for kind,g in (("diagnostic",grad),("random_control",rng.normal(size=grad.shape))):
                for rank in r.RANKS:
                    d=r.project(g,rank)
                    for scale in r.SCALES:
                        # Reuse predeclared v1 magnitudes; no tuning on fresh data.
                        m=r.patched(base,d,scale);dr=r.scored(m,mode,dev,16);rr=r.scored(m,mode,preserve,32)
                        q=r.quality(dr,ds,rr,pr,0.)
                        archive.append({"kind":kind,"rank":rank,"scale":scale,"development":dr,"retention":rr,"development_changes":r.changes(ds,dr),"retention_changes":r.changes(pr,rr),"admissible":q is not None})
                        if kind=="diagnostic" and q is not None:choices.append((q,len(archive)-1,m))
            winner=max(choices,key=lambda x:x[0],default=None);accepted=winner is not None and winner[0]>r.quality(ds,ds,pr,pr,0.)
            model=winner[2] if accepted else base
            path=out/f"{key}.npz";np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            reloaded=copy.deepcopy(base)
            with np.load(path,allow_pickle=False) as arrays:reloaded.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            assert all(torch.equal(x,reloaded.state_dict()[k]) for k,x in model.state_dict().items())
            report["arms"][key]={"base_sha256":sha,"checkpoint_sha256":r.sha(path),"hard_roots":len(hard),"hard_labels":meta,"hard_pairs":len(pairs),"failure_pairs":fail,"diagnosis_loss":loss,"development":ds,"retention":pr,"archive":archive,"selected_index":winner[1] if accepted else None}
            models[key]=(base,reloaded)
            print(key,"development",ds["proved"],ds["nodes"],"accepted",accepted,"new",archive[winner[1]]["development"]["proved"] if accepted else None,flush=True)
    memory=mem.VerifiedMemory.load(r.ROOT/"benchmarks/data/stem-verified-memory.json")
    ps,_=mb.new_panels(parts,memory);prior+=sum((list(v) for v in ps.values()),[])
    prior+=[q["formula"] for q in ind.load_panel()]
    for seed in (261308,261309):prior+=c.fresh(parts,seed,prior,True)
    fresh=c.fresh(parts,261310,prior,True)
    known={c.canonical_state((),g) for g in prior+[v[0] for k in ("train","validation","test") for v in parts[k]]}
    sig={c.canonical_state((),g) for g in fresh};assert len(sig)==120 and not sig&known
    negatives=[q["formula"] for q in ind.load_panel() if not q["expected"]]
    report["panel"]={"fresh":fresh,"prior_alpha_keys":len(known)}
    proofs={}
    for key,(base,new) in models.items():
        mode=key.split("_")[0];a=report["arms"][key];a["heldout"]={}
        for cap in (16,32,128):
            terms=[];b=r.scored(base,mode,fresh,cap);v=r.scored(new,mode,fresh,cap,terms)
            a["heldout"][str(cap)]={"base":b,"candidate":v,**r.changes(b,v)}
            if cap==128:proofs[key]={"heldout":terms}
        a["negative"]={"base":r.scored(base,mode,negatives,128),"candidate":r.scored(new,mode,negatives,128)}
        assert a["negative"]["base"]["proved"]==a["negative"]["candidate"]["proved"]==0
        print(key,"fresh",[(cap,z["base"]["proved"],z["candidate"]["proved"],z["forgotten"],z["base"]["nodes"],z["candidate"]["nodes"]) for cap,z in a["heldout"].items()],flush=True)
    report["symbolic"]={str(cap):r.evaluate(fresh,c.heuristic,cap) for cap in (16,32,128)}
    report["lean_declarations"]=t.export_lean(proofs,lean)
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoints",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.checkpoints.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(run(a.checkpoints,a.lean_out),indent=2)+"\n")
