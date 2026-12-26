"""Development-selected focused forward/learned portfolio on six new proof families."""
import argparse, functools, gzip, hashlib, itertools, json, random, statistics, time
from pathlib import Path
import torch
import stem_forward_proof as fw
import stem_selective_proof_routing as oldroute
import stem_fast_proof_execution as q
import stem_structural_stress as s
import stem_independent_panel as ind
import stem_integrated_proof_benchmark as integrated
import stem_verified_memory as m
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_bounded_weight_repair as br

ROOT=Path(__file__).resolve().parents[1]
I,A,O,F=t.I,t.A,t.O,t.FALSE
H,L,App,Pair,Case,Fst,Snd,bind=s.H,s.L,s.App,s.Pair,s.Case,s.Fst,s.Snd,s.bind

def new_templates(a,b,c,d):
    left=Case(H(1),App(App(H(2),H(6)),H(7)),App(App(H(3),H(6)),H(7)))
    right=Case(H(1),App(App(H(4),H(6)),H(7)),App(App(H(5),H(6)),H(7)))
    cross=Case(H(0),left,right)
    cont=App(H(0),L(a,App(H(1),App(H(2),H(3)))))
    neg=App(H(2),Pair(App(H(0),Fst(H(3))),App(H(1),Snd(H(3)))))
    join=Case(App(H(1),App(H(0),H(4))),App(H(2),H(5)),App(H(3),H(5)))
    distribution=Pair(L(a,Fst(App(H(0),H(1)))),L(a,Snd(App(H(0),H(1)))))
    projection=Case(H(0),Pair(Fst(H(3)),App(H(1),Snd(H(3)))),Pair(App(H(2),Snd(H(3))),Fst(H(3))))
    return {
        "crossed_disjunctions":bind([O(a,b),O(c,d),I(a,I(c,F)),I(a,I(d,F)),I(b,I(c,F)),I(b,I(d,F))],cross),
        "continuation_bridge":bind([I(I(a,b),c),I(d,b),I(a,d)],cont),
        "negative_pair_bridge":bind([I(a,b),I(c,d),I(A(b,d),F),A(a,c)],neg),
        "case_join_continuation":bind([I(O(a,b),c),I(c,O(d,a)),I(d,b),I(a,b),O(a,b)],join),
        "implication_distributes":bind([I(a,A(b,c))],distribution),
        "nested_union_projection":bind([O(A(a,b),A(c,d)),I(b,c),I(d,a)],projection),
    }

def new_panel(known,seed=261316):
    rng=random.Random(seed);seen=set(known);rows=[];counts={}
    def atom(depth):
        if depth==0 or rng.random()<.42:return rng.choice(t.ATOMS)
        return rng.choice((I,A,O))(atom(depth-1),atom(depth-1))
    for depth in (1,2):
        for _ in range(50000):
            for family,p in new_templates(*(atom(depth) for _ in range(4))).items():
                key=(family,depth)
                if counts.get(key,0)>=12:continue
                g=ind.infer_index(p);size=len(t.formula_tokens(g))
                if not 16<=size<=96:continue
                sig=c.canonical_state((),g)
                if sig in seen:continue
                seen.add(sig);counts[key]=counts.get(key,0)+1
                rows.append({"id":f"{family}_{depth}_{counts[key]}","family":family,"depth":depth,"formula":g,"expected":True,"certificate":p,"tokens":size})
            if len([k for k in counts if k[1]==depth and counts[k]==12])==6:break
        else:raise ValueError("could not fill new family panel")
    buckets={"classical_invalid":0,"constructive_invalid":0}
    for _ in range(10000):
        if all(v>=18 for v in buckets.values()):break
        a,b=atom(2),atom(2);g=rng.choice((I(I(I(a,F),F),a),I(I(I(a,b),a),a),I(a,b),I(O(a,b),A(a,b))))
        if len(t.formula_tokens(g))>96:continue
        sig=c.canonical_state((),g)
        if sig in seen:continue
        cls="classical_invalid" if ind.classical_countermodel(g) is not None else "constructive_invalid"
        if buckets[cls]>=18:continue
        w,_=integrated.countermodel(g)
        if w is None or not ind.verify_model(g,w):continue
        seen.add(sig);buckets[cls]+=1
        rows.append({"id":f"negative_{sum(buckets.values())}","family":cls,"expected":False,"formula":g,"countermodel":w,"tokens":len(t.formula_tokens(g))})
    assert len(rows)==180 and all(v==18 for v in buckets.values())
    rng.shuffle(rows);return rows

POLS={k:(k,None,1.) for k in ("symbolic","forward","forward_late_case","hybrid","classical")}
for a,b in (("forward","hybrid"),("hybrid","forward"),("forward","symbolic")):
    for frac in (.25,.5,.75):POLS[f"{a}_{b}_{int(frac*100)}"]=(a,b,frac)

def solve(g,policy,cap,models,index):
    first,second,share=POLS[policy];nodes=0;learn=0;quantum=0;facts=0;p=None
    for role,limit in ((first,cap if second is None else max(1,int(cap*share))),(second,cap)):
        if role is None or nodes>=cap:break
        limit=min(cap-nodes,limit)
        if role=="symbolic":p,k=ind.symbolic_search(g,limit)
        elif role in ("forward","forward_late_case"):
            p,r=fw.focused_forward(g,limit,case_first=role=="forward");k=r["nodes"];facts+=r["derived_facts"]
        else:
            rank,st=q.fast_rank(models[role]);r=m.solve(g,rank,index,cap=limit,recurrent=True,negative_check=False)
            p,k=r["proof"],r["nodes"];learn+=1
            if role=="hybrid":quantum+=st["scores"]
        nodes+=k
        if p is not None:break
    if nodes>cap:raise ValueError("budget overflow")
    if p is not None and not ind.check_proof(g,p):raise ValueError("invalid proof")
    return p,nodes,learn,quantum,facts

def previous_policy(g,cap):
    if cap==128:return "symbolic" if oldroute.shape(g)[2]<=2 else "hybrid_symbolic_25"
    return "classical_symbolic_50" if oldroute.shape(g)[3]<=6 else "hybrid"

def evaluate(rows,selector,cap,models,index,terms=None,previous=False):
    old={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    for k,v in old.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    index.mask.cache_clear();m.canonical.cache_clear();m.shape.cache_clear()
    out=[];start=time.perf_counter()
    try:
        for r in rows:
            g=r["formula"];start_row=time.perf_counter();pol=selector(g)
            if previous:p,nodes,lc,qr=oldroute.solve(g,pol,cap,models,index);facts=0
            else:p,nodes,lc,qr,facts=solve(g,pol,cap,models,index)
            if p is not None:
                if not r["expected"] or not ind.check_proof(g,p):raise ValueError("false proof")
                if terms is not None:terms.append((g,p))
            out.append({"id":r["id"],"expected":r["expected"],"proved":p is not None,"nodes":nodes,"learned_calls":lc,"quantum_rows":qr,"facts":facts,"policy":pol,"seconds":time.perf_counter()-start_row})
    finally:
        for k,v in old.items():setattr(c,k,v)
    return oldroute.summary(out,time.perf_counter()-start)

def run(panelpath,export):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    memory=m.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json")
    index=q.IndexedMemory(memory)
    parts=t.dataset();known=s.prior_keys(parts,memory)
    prior=oldroute.load(ROOT/"benchmarks/data/stem-structural-stress-panel.json.gz")
    dev=oldroute.load(ROOT/"benchmarks/data/stem-fast-proof-fresh-panel.json.gz")
    known|={c.canonical_state((),r["formula"]) for r in prior+dev}
    models={}
    for role in ("hybrid","classical"):
        model,_=br.load(role,261264);models[role]=q.n.NativeRanker(model,role)
    selections={};devs={}
    for cap in (16,32,128):
        results={key:evaluate(dev,lambda g,key=key:key,cap,models,index) for key in POLS}
        selected,score=oldroute.select(dev,results);selections[cap]=selected;devs[str(cap)]={"results":results,"selected":selected,"score":score}
        print("selected",cap,selected,score,flush=True)
    # Only now generate the genuinely fresh formula roots from six new
    # constructive templates. All selection used the previously disclosed panel.
    fresh=new_panel(known);panelpath.write_text(json.dumps(fresh,indent=2)+"\n")
    refs=[(r["formula"],r["certificate"]) for r in fresh if r["expected"]]
    for g,p in refs:assert ind.check_proof(g,p)
    proofs={"reference":{"heldout":refs}};out={}
    for cap,selected in selections.items():
        def routed(g):return selected["left"] if oldroute.shape(g)[selected["index"]]<=selected["threshold"] else selected["right"]
        arms={k:lambda g,k=k:k for k in ("symbolic","forward","forward_late_case","hybrid","classical")};arms["selected"]=routed
        if cap!=16:arms["previous_router"]=lambda g:previous_policy(g,cap)
        result={}
        for key,sel in arms.items():
            runs=[]
            for rep in range(3):
                terms=[];r=evaluate(fresh,sel,cap,models,index,terms if rep==0 and cap==128 else None,previous=key=="previous_router");runs.append(r)
                if rep==0 and cap==128:proofs[key]={"heldout":terms}
            result[key]={"runs":runs,"median_seconds":statistics.median(v["seconds"] for v in runs)}
            print("fresh",cap,key,runs[0]["proved"],runs[0]["positive_nodes"],runs[0]["quantum_rows"],round(result[key]["median_seconds"],5),flush=True)
        out[str(cap)]=result
    big={}
    for key in ("symbolic","forward"):
        runs=[evaluate(fresh,lambda g:key,2048,models,index) for _ in range(3)]
        big[key]={"runs":runs,"median_seconds":statistics.median(v["seconds"] for v in runs)}
    count=t.export_lean(proofs,export)
    return {"scope":"New six independently certified constructive templates and two structural regimes; development fixed on old panel; unchanged frozen hybrid weights, exact independent verification; node budget includes each forward derivation; no general superiority claim","prior_alpha_keys":len(known),"panel_sha256":hashlib.sha256(panelpath.read_bytes()).hexdigest(),"policies":POLS,"development":devs,"fresh":out,"high_budget":big,"lean_declarations":count}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--panel",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.panel,a.lean_out),indent=2)+"\n")
