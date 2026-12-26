"""New constructive proof families, generated from certified terms, not solver admission.

Frozen rankers, bounded registered portfolio routes, independent reference kernel.
No model/architecture edits; no candidate receives its proof or expected outcome.
"""
import argparse, functools, hashlib, json, random, statistics, time
from pathlib import Path
import numpy as np
import torch
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_native_ranker as n
import stem_native_ranker_fresh as f
import stem_verified_memory as m
import stem_verified_memory_benchmark as mb
import stem_independent_panel as ind
import stem_integrated_proof_benchmark as integrated
import stem_bounded_weight_repair as br

ROOT=Path(__file__).resolve().parents[1]
I,A,O,F=t.I,t.A,t.O,t.FALSE

def H(i):return ("h",i)
def L(ty,p):return ("lam",ty,p)
def App(fn,a):return ("app",fn,a)
def Pair(a,b):return ("pair",a,b)
def Case(x,l,r):return ("case",x,l,r)
def Fst(x):return ("fst",x)
def Snd(x):return ("snd",x)

def bind(types,body):
    for ty in reversed(types):body=L(ty,body)
    return body

def templates(a,b,c,d):
    return {
        "forked_cases":bind([I(O(a,b),c),I(a,d),I(b,d),O(a,b)],
            Pair(App(H(0),H(3)),Case(H(3),App(H(1),H(4)),App(H(2),H(4))))),
        "three_way_elimination":bind([O(O(a,b),c),I(a,d),I(b,d),I(c,d)],
            Case(H(0),Case(H(4),App(H(1),H(5)),App(H(2),H(5))),App(H(3),H(4)))),
        "disjunctive_currying":bind([I(A(a,b),c),I(a,O(b,d)),I(d,c),a],
            Case(App(H(1),H(3)),App(H(0),Pair(H(3),H(4))),App(H(2),H(4)))),
        "higher_order_fork":bind([I(I(a,b),c),I(c,d),a,I(a,b)],
            Pair(App(H(0),H(3)),App(H(1),App(H(0),H(3))))),
        "shared_chain":bind([A(I(a,b),I(b,c)),O(a,d)],
            Case(H(1),("inl",App(Snd(H(0)),App(Fst(H(0)),H(2))),d),("inr",c,H(2)))),
        "dual_negation":bind([I(O(a,b),c),I(c,F)],
            Pair(L(a,App(H(1),App(H(0),("inl",H(2),b)))),L(b,App(H(1),App(H(0),("inr",a,H(2))))))),
    }

def digest(x):return hashlib.sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()

def prior_keys(parts,memory):
    prior=[]
    for i,seed in enumerate((261264,261266,261268,261270,261272)):
        prior+=c.fresh(parts,seed,prior,i>=2)
    panels,_=mb.new_panels(parts,memory);prior+=sum((list(v) for v in panels.values()),[])
    prior+=[r["formula"] for r in ind.load_panel()]
    for seed in (261308,261309,261310):prior+=c.fresh(parts,seed,prior,True)
    prior += [r[0] for k in ("train","validation","test") for r in parts[k]]+parts["negative"]
    return {c.canonical_state((),g) for g in prior}

def make_panel(known,seed=261311,n_per_family=24):
    rng=random.Random(seed);seen=set(known);rows=[];counts={}
    def atom(depth):
        if depth==0 or rng.random()<.42:return rng.choice(t.ATOMS)
        return rng.choice((I,A,O))(atom(depth-1),atom(depth-1))
    # Two depth regimes balanced per family; all verified witnesses are transported
    # only to trusted evaluator. Length cap 96 deliberately exceeds training cap 42.
    for depth in (1,2):
        for _ in range(50000):
            for family,p in templates(*(atom(depth) for _ in range(4))).items():
                key=(family,depth)
                if counts.get(key,0)>=n_per_family//2:continue
                g=ind.infer_index(p);size=len(t.formula_tokens(g))
                if size>96 or size<18:continue
                sig=c.canonical_state((),g)
                if sig in seen:continue
                seen.add(sig);counts[key]=counts.get(key,0)+1
                rows.append({"id":f"{family}_{depth}_{counts[key]}","family":family,"depth":depth,"formula":g,"expected":True,"certificate":p,"tokens":size})
            if len([k for k in counts if k[1]==depth and counts[k]==n_per_family//2])==6:break
        else:raise ValueError("could not fill positive panel")
    positives=list(rows);neg=0
    # Negatives are prior-unseen mutations certified by independent Kripke
    # semantics, not mere failure of proof search. Keep both classical-invalid
    # and classically valid / intuitionistically invalid tests.
    buckets={"classical_invalid":0,"constructive_invalid":0}
    for _ in range(10000):
        if all(v>=18 for v in buckets.values()):break
        a,b=atom(2),atom(2)
        g=rng.choice((I(I(I(a,F),F),a),I(I(I(a,b),a),a),I(a,b),I(O(a,b),A(a,b))))
        if len(t.formula_tokens(g))>96:continue
        sig=c.canonical_state((),g)
        if sig in seen:continue
        cls="classical_invalid" if ind.classical_countermodel(g) is not None else "constructive_invalid"
        if buckets[cls]>=18:continue
        w,_=integrated.countermodel(g)
        if w is None or not ind.verify_model(g,w):continue
        seen.add(sig);buckets[cls]+=1;neg+=1
        rows.append({"id":f"negative_{neg}","family":cls,"depth":2,"formula":g,"expected":False,"countermodel":w,"tokens":len(t.formula_tokens(g))})
    assert len(positives)==6*n_per_family and buckets=={"classical_invalid":18,"constructive_invalid":18}
    assert len(seen)-len(known)==len(rows)
    rng.shuffle(rows)
    return rows

def route(goal,role,cap,models,memory):
    if role=="symbolic":return ind.symbolic_search(goal,cap)
    mode,seed,kind=role.split("_");rank,_=f.lazy_rank(models[(mode,int(seed))])
    if kind=="plain":return c.rollout((),goal,cap,rank)
    rr=m.solve(goal,rank,memory,cap=cap,recurrent=True,negative_check=False)
    return rr.get("proof"),rr["nodes"]

def solve(goal,policy,cap,models,memory):
    first,second,share=policy
    k=cap if second is None else max(1,int(cap*share))
    p,nodes=route(goal,first,k,models,memory)
    if p is None and second is not None and nodes<cap:
        p,nn=route(goal,second,cap-nodes,models,memory);nodes+=nn
    if nodes>cap:raise ValueError("budget overflow")
    if p is not None and not ind.check_proof(goal,p):raise ValueError("independent proof mismatch")
    return p,nodes

def evaluate(rows,policy,cap,models,memory,terms=None):
    orig={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    for k,v in orig.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    start=time.perf_counter();rec=[]
    try:
        for row in rows:
            g=row["formula"];start_row=time.perf_counter();proof,nn=solve(g,policy,cap,models,memory)
            if proof is not None:
                if not row["expected"]:raise ValueError("false positive proof")
                if terms is not None:terms.append((g,proof))
            rec.append({"id":row["id"],"family":row["family"],"expected":row["expected"],"proved":proof is not None,"nodes":nn,"seconds":time.perf_counter()-start_row})
    finally:
        for k,v in orig.items():setattr(c,k,v)
    return {"proved":sum(v["proved"] for v in rec),"nodes":sum(v["nodes"] for v in rec),"positive_nodes":sum(v["nodes"] for v in rec if v["expected"]),"seconds":time.perf_counter()-start,"rows":rec}

def run(panelpath,export):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts=t.dataset();memory=m.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json");memory.prepare()
    known=prior_keys(parts,memory)
    # Development comes exclusively from previously disclosed independent panel;
    # selection is frozen before new-panel evaluation and cannot change verifier.
    dev=[{**r,"family":"authored_regression"} for r in ind.unseen_panel()]
    models={};hashes={}
    for mode in ("hybrid","classical"):
        for seed in br.SEEDS:
            model,sha=br.load(mode,seed);models[(mode,seed)]=n.NativeRanker(model,mode);hashes[f"{mode}_{seed}"]=sha
    policies={"symbolic":("symbolic",None,1)}
    for mode in ("hybrid","classical"):
        for seed in br.SEEDS:
            for kind in ("plain","memory"):
                key=f"{mode}_{seed}_{kind}";policies[key]=(key,None,1)
    for first,second in (("symbolic","hybrid_261264_memory"),("hybrid_261264_memory","symbolic"),("symbolic","classical_261264_memory"),("classical_261264_memory","symbolic")):
        for share in (.25,.5,.75):policies[f"{first}_then_{second}_{int(share*100)}"]=(first,second,share)
    devs={key:evaluate(dev,pol,32,models,memory) for key,pol in policies.items()}
    select=max(devs,key=lambda k:(devs[k]["proved"],-devs[k]["positive_nodes"],-devs[k]["nodes"]))
    # The fresh benchmark is generated from constructive proof terms, with no
    # candidate scores involved. Save exact panel before executing any test.
    rows=make_panel(known);panelpath.write_text(json.dumps(rows,indent=2)+"\n")
    verified=[]
    for row in rows:
        if row["expected"]:assert ind.check_proof(row["formula"],row["certificate"]);verified.append((row["formula"],row["certificate"]))
        else:assert ind.verify_model(row["formula"],row["countermodel"])
    results={};proofs={"reference_witnesses":{"heldout":verified}}
    arms={k:pol for k,pol in policies.items() if pol[1] is None};arms["selected_portfolio"]=policies[select]
    for cap in (16,32,128):
        results[str(cap)]={}
        for key,pol in arms.items():
            terms=[];v=evaluate(rows,pol,cap,models,memory,terms if cap==128 else None)
            results[str(cap)][key]=v
            if cap==128:proofs[key]={"heldout":terms}
            print(cap,key,v["proved"],v["positive_nodes"],round(v["seconds"],4),flush=True)
    # Generate independent countermodels from scratch, without labels or
    # authored countermodels; shared refutation phase (separately timed).
    ref=[] 
    for row in rows:
        if row["expected"]:continue
        start=time.perf_counter();w,count=integrated.countermodel(row["formula"]);assert w is not None and ind.verify_model(row["formula"],w)
        ref.append({"id":row["id"],"model":w,"models_tested":count,"seconds":time.perf_counter()-start})
    count=t.export_lean(proofs,export)
    return {"scope":"New independently certified constructive families, whole-formula alpha-disjoint; immutable frozen models; portfolio fixed on prior authored regression; proof expansion caps matched, actual wall time reported; no external or general quantum superiority claim","prior_alpha_keys":len(known),"panel_sha256":hashlib.sha256(panelpath.read_bytes()).hexdigest(),"panel_size":len(rows),"positive_count":len(verified),"checkpoint_sha256":hashes,"policies":policies,"selected_development_policy":select,"development":devs,"results":results,"independent_refutations":ref,"lean_declarations":count}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--panel",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.panel,a.lean_out),indent=2)+"\n")
