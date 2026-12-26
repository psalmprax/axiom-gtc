"""Re-select registered focusing arms using accuracy-constrained prior elapsed time.

Both prior fresh panels are now disclosed development. Freeze the cost-aware
choice before generating a third fresh alpha-disjoint panel; no weights or
verifier are modified.
"""
import argparse, hashlib, json, statistics
from pathlib import Path
import torch
import stem_learned_case_focusing as cf
import stem_forward_routing_benchmark as b
import stem_selective_proof_routing as oldroute
import stem_fast_proof_execution as q
import stem_structural_stress as s
import stem_verified_memory as m
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_bounded_weight_repair as br

ROOT=Path(__file__).resolve().parents[1]
def choose(prior,cap):
    a=prior["development"][str(cap)]["results"];b=prior["fresh"][str(cap)]
    target=(max(v["proved"] for v in a.values()),max(v["runs"][0]["proved"] for v in b.values()))
    scores={}
    for arm in cf.ARMS:
        proofs=(a[arm]["proved"],b[arm]["runs"][0]["proved"])
        score=a[arm]["seconds"]+b[arm]["median_seconds"]
        scores[arm]={"proofs":proofs,"eligible":proofs==target,"combined_seconds":score}
    eligible=[arm for arm,v in scores.items() if v["eligible"]]
    if not eligible:raise ValueError("no cross-panel accuracy-preserving policy")
    return min(eligible,key=lambda arm:scores[arm]["combined_seconds"]),target,scores

def run(previous,dev1,dev2,panelpath,lean):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    prior=json.loads(previous.read_text());selected={}
    for cap in (32,128):
        arm,target,scores=choose(prior,cap);selected[str(cap)]={"arm":arm,"target":target,"scores":scores}
        print("cost-aware selected",cap,arm,target,flush=True)
    mem=m.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json");index=q.IndexedMemory(mem)
    known=s.prior_keys(t.dataset(),mem)
    old=oldroute.load(ROOT/"benchmarks/data/stem-structural-stress-panel.json.gz")+oldroute.load(ROOT/"benchmarks/data/stem-fast-proof-fresh-panel.json.gz")+oldroute.load(dev1)+oldroute.load(dev2)
    known|={c.canonical_state((),r["formula"]) for r in old}
    fresh=b.new_panel(known,261318);panelpath.write_text(json.dumps(fresh,indent=2)+"\n")
    models={}
    for role in ("hybrid","classical"):
        model,_=br.load(role,261264);models[role]=q.n.NativeRanker(model,role)
    proofs={};results={}
    for cap in (32,128,2048):
        arms=("symbolic","forward","forward_heuristic","hybrid","forward_then_hybrid","forward_then_classical") if cap!=2048 else ("symbolic","forward")
        res={}
        for arm in arms:
            runs=[]
            for rep in range(3):
                terms=[];v=cf.evaluate(fresh,arm,cap,models,index,terms if rep==0 and cap==128 else None);runs.append(v)
                if rep==0 and cap==128:proofs[arm]={"heldout":terms}
            res[arm]={"runs":runs,"median_seconds":statistics.median(v["seconds"] for v in runs)}
            print("fresh",cap,arm,runs[0]["proved"],runs[0]["positive_nodes"],runs[0]["quantum_rows"],round(res[arm]["median_seconds"],5),flush=True)
        results[str(cap)]=res
    count=t.export_lean(proofs,lean)
    return {"scope":"Accuracy-constrained cost-aware selector frozen on two disclosed six-family panels; third alpha-disjoint substitution panel; all roles immutable, no checkpoint updates","prior_alpha_keys":len(known),"panel_sha256":hashlib.sha256(panelpath.read_bytes()).hexdigest(),"selected":selected,"fresh":results,"lean_declarations":count}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",type=Path,required=True);p.add_argument("--dev1",type=Path,required=True);p.add_argument("--dev2",type=Path,required=True);p.add_argument("--panel",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.prior,a.dev1,a.dev2,a.panel,a.lean_out),indent=2)+"\n")
