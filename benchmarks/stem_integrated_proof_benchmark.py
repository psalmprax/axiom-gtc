"""Integrated recurrent proof memory and independent constructive semantics.

No positive labels or authored countermodels enter the solver. Each arm uses
the same 128 proof-node cap, then the same bounded independent refutation
search. Countermodels are generated from scratch and verified independently.
"""
import argparse,functools,hashlib,itertools,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_native_ranker as n
import stem_native_ranker_fresh as f
import stem_theorem_profiles as old
import stem_verified_memory as m
import stem_independent_panel as ind
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frames(n):
    # All rooted, reflexive, transitive DAG posets with fixed topo ordering
    # (covers finite partial-order frames up to isomorphism).
    edges=list(itertools.combinations(range(1,n),2));seen=set()
    for bits in range(1<<len(edges)):
        s=[set(range(n))]+[{i} for i in range(1,n)]
        for j,(a,b) in enumerate(edges):
            if bits>>j&1:s[a].add(b)
        for a in range(n-1,0,-1):
            for b in tuple(s[a]):s[a]|=s[b]
        v=tuple(tuple(sorted(x)) for x in s)
        if v not in seen:seen.add(v);yield v
def countermodel(goal,max_worlds=4):
    # Enumerate monotone valuations on bounded finite frames. Evaluate
    # formula truth at every node as an integer bitset, independent of proof search.
    tested=0
    for nw in range(1,max_worlds+1):
        for frame in frames(nw):
            allmask=(1<<nw)-1
            ups=[v for v in range(1<<nw) if all(not(v>>i&1) or all(v>>j&1 for j in frame[i]) for i in range(nw))]
            succ=[sum(1<<j for j in a) for a in frame]
            def truth(g,env):
                if isinstance(g,str):return 0 if g==t.FALSE else env[g]
                o,a,b=g;x,y=truth(a,env),truth(b,env)
                if o=="A":return x&y
                if o=="O":return x|y
                bad=x&~y;return sum(1<<i for i in range(nw) if not succ[i]&bad)&allmask
            for values in itertools.product(ups,repeat=4):
                tested+=1;env=dict(zip(t.ATOMS,values))
                if not truth(goal,env)&1:
                    model={"root":0,"successors":frame,"valuation":env}
                    if not ind.verify_model(goal,model):raise ValueError("independent model validation")
                    return model,tested
    return None,tested
def train_memory(path):
    parts=t.dataset();mem=m.VerifiedMemory()
    for goal,_,proof,_ in parts["train"]:
        if not ind.check_proof(goal,proof):raise ValueError("training certificate")
        mem.admit(goal,proof)
    for goal in (t.I("P","Q"),t.A("P","Q"),t.I(t.O("P","Q"),"P")):
        a=m.find_counterexample(goal);mem.admit_counterexample(goal,a)
    mem.save(path);mem=m.VerifiedMemory.load(path);mem.prepare()
    return mem
def native(mode):
    p=ROOT/f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-261264.npz"
    with np.load(p) as w:
        model=c.Model(mode,w["body.0.weight"].shape[1]);model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return n.NativeRanker(model,mode),sha(p)
def run(work,leanout=None):
    work.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();mem=train_memory(work/"train-proof-memory.json");memtime=time.perf_counter()-start
    panel=ind.load_panel();audit=ind.verify_panel(panel)
    # p26 was reported as alpha-overlap with prior fresh panel before model evaluation.
    # Also exclude any closed lemma already in the frozen memory (none is assumed).
    known=mem.root_keys();overlap=[r["id"] for r in panel if m.canonical((),r["formula"])[0] in known]
    excluded=sorted(set(overlap+["p26"]));rows=tuple(r for r in panel if r["id"] not in excluded)
    modes={mode:native(mode) for mode in ("hybrid","classical")}
    arms=("symbolic","hybrid_native","classical_native","hybrid_memory","classical_memory")
    results={};proofs={}
    copies={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    # same frame search once per call, no outcome caching across methods
    for arm in arms:
        results[arm]=[];proofs[arm]={"heldout":[]}
        for rep in range(3):
            for k,v in copies.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
            if arm!="symbolic":rank,stats=f.lazy_rank(modes[arm.split("_")[0]][0])
            rec=[]
            for row in rows:
                goal=row["formula"];start=time.perf_counter()
                if arm=="symbolic":
                    proof,nodes=ind.symbolic_search(goal,128);hits=0;ce=None
                else:
                    rr=m.solve(goal,rank,mem if arm.endswith("memory") else None,cap=128,recurrent=arm.endswith("memory"),negative_check=True)
                    proof=rr.get("proof");nodes=rr["nodes"];hits=rr["memory_hits"];ce=rr.get("counterexample")
                ptime=time.perf_counter()-start
                status="abstain";model=None;ctest=0
                if proof is not None:
                    if not ind.check_proof(goal,proof):raise ValueError("independent type verifier")
                    status="proved"
                    if rep==0:proofs[arm]["heldout"].append((goal,proof))
                else:
                    if ce is not None:
                        model={"root":0,"successors":((0,),),"valuation":{k:int(v) for k,v in ce.items()}}
                        if not ind.verify_model(goal,model):raise ValueError("independent classical model verifier")
                    else:model,ctest=countermodel(goal)
                    if model is not None:status="refuted"
                correct=(status=="proved" and row["expected"]) or (status=="refuted" and not row["expected"])
                if status!="abstain" and not correct:raise ValueError("false certification")
                rec.append({"id":row["id"],"expected":row["expected"],"status":status,"nodes":nodes,"memory_hits":hits,"proof_seconds":ptime,"countermodel_tests":ctest,"seconds":time.perf_counter()-start,"countermodel":model})
            v={"cases":len(rec),"proved":sum(q["status"]=="proved" for q in rec),"refuted":sum(q["status"]=="refuted" for q in rec),"abstained":sum(q["status"]=="abstain" for q in rec),"nodes":sum(q["nodes"] for q in rec),"memory_hits":sum(q["memory_hits"] for q in rec),"countermodel_tests":sum(q["countermodel_tests"] for q in rec),"proof_seconds":sum(q["proof_seconds"] for q in rec),"seconds":sum(q["seconds"] for q in rec),"rows":rec}
            results[arm].append(v);print(arm,rep,v["proved"],v["refuted"],v["abstained"],v["nodes"],v["memory_hits"],v["seconds"],flush=True)
    for k,v in copies.items():setattr(c,k,v)
    count=t.export_lean(proofs,leanout) if leanout else 0
    return {"scope":"Independent authored panel, frozen training-only verified proof memory, shared 128 proof-node cap then independent finite Kripke search on <=4-world rooted posets if unsolved. No expected labels or countermodels enter solver. Proof and generated countermodels independently checked. No general theorem or quantum superiority claim.","panel_audit":audit,"prior_overlap_excluded":["p26"],"frozen_memory_closed_lemma_overlap":overlap,"evaluated_ids":[r["id"] for r in rows],"training_memory_bytes":(work/"train-proof-memory.json").stat().st_size,"training_memory_sha256":sha(work/"train-proof-memory.json"),"training_memory_entries":mem.entries,"memory_build_seconds":memtime,"checkpoint_sha256":{k:v[1] for k,v in modes.items()},"lean_theorem_declarations":count,"results":{k:{"runs":v,"median_seconds":statistics.median(r["seconds"] for r in v)} for k,v in results.items()}}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--work",required=True,type=Path);p.add_argument("--lean-out",type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a.out.write_text(json.dumps(run(a.work,a.lean_out),indent=2)+"\n")
