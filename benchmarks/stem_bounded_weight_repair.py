"""Offline R3-inspired checkpoint repair on the frozen STEM proof-action rankers.

Finite, predeclared candidate grid; no generated source, recursive editor updates,
tool access or deployment. The independent proof checker and budgets are unchanged.
"""
import argparse, copy, hashlib, json, time, functools
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_native_ranker as n
import stem_native_ranker_fresh as f
import stem_independent_panel as ind
import stem_verified_memory as mem
import stem_verified_memory_benchmark as mb
import stem_workflow_asgm as asgm

ROOT=Path(__file__).resolve().parents[1]
LAYER="body.2.weight"
CAP=32
SCALES=(.025,.10,.25,.50)
RANKS=(1,2)
SEEDS=(261264,261265)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(mode,seed):
    path=ROOT/f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-{seed}.npz"
    with np.load(path,allow_pickle=False) as w:
        model=c.Model(mode,w["body.0.weight"].shape[1]);model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return model.eval(),sha(path)

def direction(model,rows):
    """Gradient diagnosis of misordered/low-margin *training* actions only."""
    a,b,u,v=rows
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        mask=torch.cat([(model(a[i:i+128])-model(b[i:i+128]))<.25 for i in range(0,len(a),128)])
    if not mask.any():raise ValueError("no diagnostic pairs")
    a,b=a[mask],b[mask];total=0.
    for i in range(0,len(a),128):
        loss=F.softplus(model(b[i:i+128])-model(a[i:i+128])).sum()/len(a)
        total+=float(loss.detach());loss.backward()
    g=-dict(model.named_parameters())[LAYER].grad.detach().numpy().astype(np.float64)
    model.zero_grad(set_to_none=True)
    return g,int(mask.sum()),total

def project(g,rank):
    if rank not in RANKS or g.shape!=(8,32) or not np.isfinite(g).all():raise ValueError("invalid bounded patch")
    u,s,v=np.linalg.svd(g,full_matrices=False)
    d=(u[:,:rank]*s[:rank])@v[:rank]
    q=np.linalg.norm(d)
    if not q:raise ValueError("degenerate patch")
    return d/q

def patched(model,delta,scale):
    if scale not in SCALES or delta.shape!=(8,32) or not np.isfinite(delta).all() or abs(np.linalg.norm(delta)-1)>1e-10 or np.linalg.matrix_rank(delta,tol=1e-8)>2:raise ValueError("invalid patch")
    out=copy.deepcopy(model)
    with torch.no_grad():
        w=dict(out.named_parameters())[LAYER]
        w.add_(torch.from_numpy(delta*scale*float(w.norm())).to(w.dtype))
    return out.eval()

def evaluate(rows,rank,cap=CAP,terms=None):
    original={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    start=time.perf_counter();out=[]
    try:
        for k,v in original.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
        for g in rows:
            p,nn=c.rollout((),g,cap,rank)
            if p is not None:
                if not ind.check_proof(g,p):raise ValueError("independent proof mismatch")
                if terms is not None:terms.append((g,p))
            out.append((p is not None,nn))
    finally:
        for k,v in original.items():setattr(c,k,v)
    return {"proved":sum(x[0] for x in out),"nodes":sum(x[1] for x in out),"seconds":time.perf_counter()-start,"solved":[x[0] for x in out],"row_nodes":[x[1] for x in out]}

def scored(model,mode,rows,cap=CAP,terms=None):
    rank,_=f.lazy_rank(n.NativeRanker(model,mode))
    return evaluate(rows,rank,cap,terms)
def changes(base,candidate):
    return {"repaired":sum(not a and b for a,b in zip(base["solved"],candidate["solved"])),"forgotten":sum(a and not b for a,b in zip(base["solved"],candidate["solved"]))}
def quality(result,base,retention,base_retention,loss):
    # No loss of any previously solved development or retention proof.
    if changes(base,result)["forgotten"] or changes(base_retention,retention)["forgotten"]:return None
    return (result["proved"],-result["nodes"],retention["proved"],-loss)

def run(outdir,leanout):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts=t.dataset();tr,seen,trmeta=c.labels(parts["train"],canonical=True)
    va,_,vameta=c.labels(parts["validation"],seen,canonical=True)
    train,valid=c.tensors(c.pairs(tr)),c.tensors(c.pairs(va))
    # Preserve the frozen original training and validation rows. Fresh panel is
    # generated only after selection; no held-out scores enter the patch grid.
    dev=[r[0] for r in parts["validation"]];ret=[r[0] for r in parts["train"]]
    report={"scope":"R3-inspired offline diagnostic weight editing; finite fixed rank/scale search archive, not self-editing or recursive editor evolution","layer":LAYER,"cap":CAP,"ranks":RANKS,"scales":SCALES,"training":trmeta,"validation":vameta,"arms":{}}
    models={}
    for mode in ("hybrid","classical"):
        for seed in SEEDS:
            key=f"{mode}_{seed}";base,base_sha=load(mode,seed);start=time.perf_counter()
            bd=scored(base,mode,dev);br=scored(base,mode,ret);loss,acc=c.val(base,valid)
            grad,fail,diag=direction(base,train)
            rng=np.random.default_rng(seed);random_direction=rng.normal(size=grad.shape)
            archive=[];candidates=[]
            # Fixed enumeration includes matched-norm random patch controls; all
            # candidates and rejections retained. No mutation of ranking code.
            for kind,g in (("diagnostic",grad),("random_control",random_direction)):
                for rank in RANKS:
                    d=project(g,rank)
                    for scale in SCALES:
                        m=patched(base,d,scale);dr=scored(m,mode,dev);rr=scored(m,mode,ret)
                        vl,va=c.val(m,valid);q=quality(dr,bd,rr,br,vl)
                        rec={"kind":kind,"rank":rank,"scale":scale,"development":dr,"retention":rr,"development_changes":changes(bd,dr),"retention_changes":changes(br,rr),"validation_pair_loss":vl,"validation_pair_accuracy":va,"admissible":q is not None}
                        archive.append(rec)
                        if q is not None:candidates.append((q,len(archive)-1,m))
            baseline_quality=quality(bd,bd,br,br,loss)
            winner=max(candidates,key=lambda x:x[0],default=None)
            # Strict development lexicographic improvement required; frozen
            # checkpoint wins ties. Random control cannot be chosen as a
            # diagnostic repair: report independently against same budget.
            diagnostics=[x for x in candidates if archive[x[1]]["kind"]=="diagnostic"]
            choice=max(diagnostics,key=lambda x:x[0],default=None)
            accepted=choice is not None and choice[0]>baseline_quality
            selected=choice[2] if accepted else base
            path=outdir/f"{key}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in selected.state_dict().items()})
            # Read back actual checkpoint and compare weights bitwise.
            verify=copy.deepcopy(base)
            with np.load(path,allow_pickle=False) as arrays:verify.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            assert all(torch.equal(x,verify.state_dict()[k]) for k,x in selected.state_dict().items())
            report["arms"][key]={"base_sha256":base_sha,"base_development":bd,"base_retention":br,"base_validation_pair_loss":loss,"base_validation_pair_accuracy":acc,"failure_pairs":fail,"diagnosis_loss":diag,"archive":archive,"selected_index":choice[1] if accepted else None,"best_any_index":winner[1] if winner else None,"checkpoint_sha256":sha(path),"search_seconds":time.perf_counter()-start}
            models[key]=(base,verify)
            print(key,"development",bd["proved"],bd["nodes"],"accepted",accepted,"selected",choice[1] if accepted else None,flush=True)
    # Strictly new whole-formula alpha classes; prior ASGM and memory panels excluded.
    memory=mem.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json")
    prior=[]
    for i,seed in enumerate((261264,261266,261268,261270,261272)):prior+=c.fresh(parts,seed,prior,i>=2)
    panels,_=mb.new_panels(parts,memory);prior+=sum((list(v) for v in panels.values()),[])
    prior+=[r["formula"] for r in ind.load_panel()]
    prior+=c.fresh(parts,261308,prior,True)
    fresh=c.fresh(parts,261309,prior,True)
    known={c.canonical_state((),g) for g in prior+[v[0] for k in ("train","validation","test") for v in parts[k]]}
    sig={c.canonical_state((),g) for g in fresh}
    assert len(sig)==120 and not sig&known
    independent=[r["formula"] for r in ind.load_panel() if r["expected"] and r["id"]!="p26"]
    negatives=[r["formula"] for r in ind.load_panel() if not r["expected"]]
    report["panel"]={"fresh":fresh,"prior_alpha_keys":len(known),"independent_regression":independent,"negative_regression":negatives}
    proofs={}
    for key,(base,new) in models.items():
        mode=key.split("_")[0];r=report["arms"][key];r["heldout"]={}
        for name,rows in (("fresh",fresh),("independent_regression",independent),("negative_regression",negatives)):
            r["heldout"][name]={}
            for cap in (32,128):
                terms=[];b=scored(base,mode,rows,cap);a=scored(new,mode,rows,cap,terms)
                if name=="negative_regression":assert b["proved"]==a["proved"]==0
                elif cap==128:proofs[key+"_"+name]={"heldout":terms}
                r["heldout"][name][str(cap)]={"base":b,"candidate":a,**changes(b,a)}
        print(key,"fresh",[(cap,v["base"]["proved"],v["candidate"]["proved"],v["base"]["nodes"],v["candidate"]["nodes"],v["forgotten"]) for cap,v in r["heldout"]["fresh"].items()],flush=True)
    report["symbolic"]={}
    for cap in (32,128):
        report["symbolic"][str(cap)]=evaluate(fresh,lambda ctx,g,aa:c.heuristic(ctx,g,aa),cap)
    report["lean_declarations"]=t.export_lean(proofs,leanout)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoints",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.checkpoints.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(run(a.checkpoints,a.lean_out),indent=2)+"\n")
