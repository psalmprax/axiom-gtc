"""Use learned ordering only at ambiguous constructive disjunction branches.

No learned output is itself a proof; legal action permutation, actual
expansion charge, and independent final proof checker remain immutable.
"""
import argparse, functools, gzip, hashlib, json, statistics, time
from pathlib import Path
import torch
import stem_forward_routing_benchmark as b
import stem_forward_proof as fw
import stem_selective_proof_routing as oldroute
import stem_fast_proof_execution as q
import stem_structural_stress as s
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_verified_memory as m
import stem_independent_panel as ind
import stem_bounded_weight_repair as br

ROOT=Path(__file__).resolve().parents[1]
ARMS=("symbolic","forward","forward_heuristic","forward_hybrid","forward_classical","hybrid","classical","forward_then_hybrid","hybrid_then_forward","forward_then_classical")

def solve(g,arm,cap,models,index):
    if arm not in ARMS:raise ValueError("unknown arm")
    if "_then_" in arm:
        first,second=arm.split("_then_")
        p,n,lc,qr=solve(g,first,max(1,cap//2),models,index)
        if p is None and n<cap:
            p,nn,cc,qq=solve(g,second,cap-n,models,index);n+=nn;lc+=cc;qr+=qq
        if n>cap:raise ValueError("budget overflow")
        return p,n,lc,qr
    if arm=="symbolic":
        p,k=ind.symbolic_search(g,cap);return p,k,0,0
    if arm in ("hybrid","classical"):
        rank,st=q.fast_rank(models[arm]);r=m.solve(g,rank,index,cap=cap,recurrent=True,negative_check=False)
        return r["proof"],r["nodes"],st["calls"],st["scores"] if arm=="hybrid" else 0
    if arm=="forward":
        rank=None;stats={}
    elif arm=="forward_heuristic":
        rank=c.heuristic;stats={}
    else:
        mode=arm.split("_")[1];rank,stats=q.fast_rank(models[mode])
    p,stats_fw=fw.focused_forward(g,cap,case_rank=rank)
    return p,stats_fw["nodes"],stats.get("calls",0),stats.get("scores",0) if arm=="forward_hybrid" else 0

def evaluate(rows,arm,cap,models,index,terms=None):
    old={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    for k,v in old.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    index.mask.cache_clear();m.canonical.cache_clear();m.shape.cache_clear()
    out=[];start=time.perf_counter()
    try:
        for r in rows:
            start_row=time.perf_counter();g=r["formula"];p,n,lc,qr=solve(g,arm,cap,models,index)
            if p is not None:
                if not r["expected"] or not ind.check_proof(g,p):raise ValueError("false proof")
                if terms is not None:terms.append((g,p))
            out.append({"id":r["id"],"expected":r["expected"],"proved":p is not None,"nodes":n,"learned_calls":lc,"quantum_rows":qr,"seconds":time.perf_counter()-start_row})
    finally:
        for k,v in old.items():setattr(c,k,v)
    return oldroute.summary(out,time.perf_counter()-start)

def run(devpath,panelpath,export):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    memory=m.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json");index=q.IndexedMemory(memory)
    parts=t.dataset();known=s.prior_keys(parts,memory)
    prior=oldroute.load(ROOT/"benchmarks/data/stem-structural-stress-panel.json.gz")+oldroute.load(ROOT/"benchmarks/data/stem-fast-proof-fresh-panel.json.gz")
    # The first six-new-family panel is now disclosed and used only as dev.
    dev=oldroute.load(devpath);known|={c.canonical_state((),r["formula"]) for r in prior+dev}
    models={}
    for role in ("hybrid","classical"):
        model,_=br.load(role,261264);models[role]=q.n.NativeRanker(model,role)
    selections={};devs={}
    for cap in (16,32,128):
        r={arm:evaluate(dev,arm,cap,models,index) for arm in ARMS}
        select=max(r,key=lambda k:oldroute.quality(r[k]));selections[cap]=select
        devs[str(cap)]={"selected":select,"results":r}
        print("selected",cap,select,oldroute.quality(r[select]),flush=True)
    # No heldout result has been queried. Generate new alpha-disjoint roots using
    # the six disclosed new templates but a distinct seed.
    fresh=b.new_panel(known,261317);panelpath.write_text(json.dumps(fresh,indent=2)+"\n")
    refs=[(r["formula"],r["certificate"]) for r in fresh if r["expected"]]
    proofs={"reference":{"heldout":refs}};out={}
    for cap,selected in selections.items():
        result={}
        for arm in ARMS:
            runs=[]
            for rep in range(3):
                terms=[];r=evaluate(fresh,arm,cap,models,index,terms if rep==0 and cap==128 else None);runs.append(r)
                if rep==0 and cap==128:proofs[arm]={"heldout":terms}
            result[arm]={"runs":runs,"median_seconds":statistics.median(v["seconds"] for v in runs)}
            print("fresh",cap,arm,runs[0]["proved"],runs[0]["positive_nodes"],runs[0]["quantum_rows"],round(result[arm]["median_seconds"],5),flush=True)
        out[str(cap)]=result
    count=t.export_lean(proofs,export)
    return {"scope":"Same six new constructive families, independently generated alpha-disjoint roots; fixed selective branch-ranking and fallback policies; selection on disclosed development, no checkpoint updates","prior_alpha_keys":len(known),"panel_sha256":hashlib.sha256(panelpath.read_bytes()).hexdigest(),"development":devs,"fresh":out,"lean_declarations":count}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dev",type=Path,required=True);p.add_argument("--panel",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.dev,a.panel,a.lean_out),indent=2)+"\n")
