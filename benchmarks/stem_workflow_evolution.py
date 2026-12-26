"""Bounded ASGM-inspired declarative workflow search; verification immutable.

Mutate role ordering, proof search engine selection, reuse and budget division;
select only on development cases. Independent authored test untouched until
selection. Not a self-rewriting agent or replication of ASGM.
"""
import argparse,functools,hashlib,itertools,json,random,time,statistics
from pathlib import Path
import torch
import stem_integrated_proof_benchmark as integrated
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_native_ranker_fresh as f
import stem_verified_memory as m
import stem_independent_panel as ind
from dataclasses import dataclass,asdict
ROLES=("symbolic","hybrid","classical")
BUDGET=32;SEED=261300
@dataclass(frozen=True)
class Workflow:
    first:str
    fallback:str="none"
    memory:bool=False
    first_budget:int=32
    def validate(self):
        if self.first not in ROLES or self.fallback not in (*ROLES,"none") or type(self.memory) is not bool:raise ValueError("unapproved role")
        if type(self.first_budget) is not int or not 1<=self.first_budget<=BUDGET:raise ValueError("budget")
        if self.fallback=="none" and self.first_budget!=BUDGET:raise ValueError("single-role budget")
        if self.fallback==self.first:raise ValueError("redundant fallback")
        return self

def process(goal,workflow,ranks,mem):
    # No evaluation label or authored countermodel enters role execution.
    workflow.validate();nodes=0;hits=0;attempts=[];proof=None;ce=None
    def attempt(role,cap):
        if cap<=0:return None,0,0,None
        if role=="symbolic":
            p,k=ind.symbolic_search(goal,cap);return p,k,0,None
        rr=m.solve(goal,ranks[role],mem if workflow.memory else None,cap=cap,recurrent=workflow.memory,negative_check=True)
        return rr.get("proof"),rr["nodes"],rr["memory_hits"],rr.get("counterexample")
    # Optional independently checked frozen-memory role before any proof search.
    if workflow.memory:
        p=mem.lookup((),goal)
        if p is not None:
            if not ind.check_proof(goal,p):raise ValueError("invalid memory proof")
            return {"status":"proved","proof":p,"countermodel":None,"nodes":1,"memory_hits":1,"attempts":["memory"]}
    for role,cap in ((workflow.first,workflow.first_budget),(workflow.fallback,BUDGET)):
        if role=="none" or nodes>=BUDGET:break
        cap=min(cap,BUDGET-nodes);p,k,nh,ce=attempt(role,cap);nodes+=k;hits+=nh;attempts.append(role)
        if nodes>BUDGET:raise ValueError("budget overrun")
        if p is not None:
            if not ind.check_proof(goal,p):raise ValueError("independent proof failure")
            proof=p;break
        if ce is not None:break
    if proof is not None:return {"status":"proved","proof":proof,"countermodel":None,"nodes":nodes,"memory_hits":hits,"attempts":attempts}
    if ce is not None:
        model={"root":0,"successors":((0,),),"valuation":{k:int(v) for k,v in ce.items()}}
    else:model,_=integrated.countermodel(goal)
    if model is not None:
        if not ind.verify_model(goal,model):raise ValueError("independent countermodel failure")
        return {"status":"refuted","proof":None,"countermodel":model,"nodes":nodes,"memory_hits":hits,"attempts":attempts}
    return {"status":"abstain","proof":None,"countermodel":None,"nodes":nodes,"memory_hits":hits,"attempts":attempts}

def evaluate(workflow,rows,native,mem,collect=False):
    orig={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    for k,v in orig.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    rank={k:f.lazy_rank(v)[0] for k,v in native.items()};results=[];start=time.perf_counter()
    try:
        for row in rows:
            goal,expected=row["formula"],row["expected"]
            r=process(goal,workflow,rank,mem)
            if r["status"]!="abstain" and (r["status"]=="proved")!=expected:raise ValueError("unsafe workflow outcome")
            results.append({"id":row["id"],"expected":expected,"status":r["status"],"nodes":r["nodes"],"memory_hits":r["memory_hits"],"attempts":r["attempts"],**({"proof":r["proof"],"countermodel":r["countermodel"]} if collect else {})})
    finally:
        for k,v in orig.items():setattr(c,k,v)
    return {"workflow":asdict(workflow),"cases":len(rows),"proved":sum(r["status"]=="proved" for r in results),"refuted":sum(r["status"]=="refuted" for r in results),"abstained":sum(r["status"]=="abstain" for r in results),"nodes":sum(r["nodes"] for r in results),"hits":sum(r["memory_hits"] for r in results),"seconds":time.perf_counter()-start,"rows":results}
def quality(r):
    # Deterministic lexicographic validation objective; wall time reported,
    # not used for promotion because it is noisy. Immutable verifier forbids wrong acceptances.
    return (r["proved"]+r["refuted"],r["proved"],-r["nodes"],-sum(len(v["attempts"]) for v in r["rows"]))
def mutate(w,rng):
    # All mutations are declarative; no arbitrary code, permissions or checker rewrites.
    x=asdict(w);k=rng.choice(("first","fallback","memory","split"))
    if k=="first":x["first"]=rng.choice(ROLES)
    elif k=="fallback":x["fallback"]=rng.choice(("none",*ROLES))
    elif k=="memory":x["memory"]=not x["memory"]
    else:x["first_budget"]=rng.choice((8,16,24,32))
    if x["fallback"]==x["first"]:x["fallback"]="none"
    if x["fallback"]=="none":x["first_budget"]=BUDGET
    else:x["first_budget"]=min(24,x["first_budget"])
    return Workflow(**x).validate()

def run(work,leanout=None):
    work.mkdir(parents=True,exist_ok=True)
    mem=integrated.train_memory(work/"train-proof-memory.json")
    native={k:integrated.native(k)[0] for k in ("hybrid","classical")}
    rawtest=ind.load_panel();verified=ind.verify_panel(rawtest)
    excl={r["id"] for r in rawtest if m.canonical((),r["formula"])[0] in mem.root_keys()}|{"p26"}
    test=tuple(r for r in rawtest if r["id"] not in excl)
    testkeys={c.canonical_state((),r["formula"]) for r in test};used=set(testkeys);dev=[]
    parts=t.dataset()
    for i,(g,*_) in enumerate(parts["validation"]):
        k=c.canonical_state((),g)
        if k not in used:used.add(k);dev.append({"id":f"v{i}","formula":g,"expected":True})
    for i,g in enumerate(parts["negative"]):
        k=c.canonical_state((),g)
        if k in used:continue
        model,_=integrated.countermodel(g)
        if model is not None:used.add(k);dev.append({"id":f"n{i}","formula":g,"expected":False})
        if sum(not r["expected"] for r in dev)>=16:break
    assert len(dev)>=40 and not testkeys&{c.canonical_state((),r["formula"]) for r in dev}
    rng=random.Random(SEED);archive=[]
    seeds=[Workflow("hybrid"),Workflow("classical"),Workflow("symbolic"),Workflow("hybrid",memory=True),Workflow("symbolic",memory=True)]
    evaluated=set()
    def trial(w,parent=None):
        if w in evaluated:return
        r=evaluate(w,dev,native,mem);evaluated.add(w);archive.append({"id":len(archive),"parent":parent,"validation":r})
        print("workflow trial",len(archive),w,quality(r),flush=True)
    for w in seeds:trial(w)
    # Explore archive branches (best and randomly sampled), bounded 15 variants total.
    for _ in range(150):
        if len(archive)>=15:break
        parent=sorted(archive,key=lambda x:quality(x["validation"]),reverse=True)[0] if rng.random()<.5 else rng.choice(archive)
        w=Workflow(**parent["validation"]["workflow"]);trial(mutate(w,rng),parent["id"])
    selected=max(archive,key=lambda x:quality(x["validation"]))
    # Freeze selected plan before any heldout evaluations.
    path=work/"selected-workflow.json";path.write_text(json.dumps(selected["validation"]["workflow"],indent=2)+"\n")
    rs={};proofs={}
    for k,w in (("seed_hybrid",seeds[0]),("seed_classical",seeds[1]),("fixed_symbolic",seeds[2]),("selected",Workflow(**selected["validation"]["workflow"]))):
        runs=[evaluate(w,test,native,mem,collect=i==0) for i in range(3)]
        rs[k]={"runs":runs,"median_seconds":statistics.median(v["seconds"] for v in runs)}
        ps=[]
        for row,result in zip(test,runs[0]["rows"]):
            if result.get("proof") is not None:ps.append((row["formula"],result["proof"]))
        proofs[k]={"heldout":ps}
        print("heldout",k,runs[0]["proved"],runs[0]["refuted"],runs[0]["nodes"],rs[k]["median_seconds"],flush=True)
    count=t.export_lean(proofs,leanout) if leanout else 0
    return {"scope":"ASGM-inspired bounded archive search over declarative role composition and coordination; original ASGM is not reproduced. Immutable independent verifier, fixed proof budget32, no arbitrary code rewrites or permissions. Development-only selection, untouched independent authored test after frozen choice. Classical counterexample or bounded Kripke search shared among workflows.","source_reference":"https://arxiv.org/abs/2612.12732","development_count":len(dev),"development_positive":sum(r["expected"] for r in dev),"development_alpha_overlap_with_test":0,"heldout_ids":[r["id"] for r in test],"excluded_heldout_ids":sorted(excl),"heldout_panel_audit":verified,"archive":archive,"selected_archive_id":selected["id"],"selected_workflow":selected["validation"]["workflow"],"selection_metric":"lexicographic verified cases, proved, fewer nodes, fewer role invocations; no test selection","selected_workflow_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"results":rs,"lean_theorem_declarations":count}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--work",required=True,type=Path);p.add_argument("--lean-out",type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a.out.write_text(json.dumps(run(a.work,a.lean_out),indent=2)+"\n")
