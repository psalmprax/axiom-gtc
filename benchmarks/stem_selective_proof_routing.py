"""Fixed shallow routing experiment, selected solely on previous structural panel.

No checkpoint updates. Candidate can dispatch to independently checked symbolic
or native learned search; all expansions count against the same finite cap.
"""
import argparse, functools, gzip, json, statistics, time, itertools
from pathlib import Path
import torch
import stem_fast_proof_execution as q
import stem_structural_stress as s
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_verified_memory as m
import stem_independent_panel as ind
import stem_bounded_weight_repair as br

POLS={"symbolic":("symbolic",None,1.),"hybrid":("hybrid",None,1.),"classical":("classical",None,1.)}
for a,b in (("symbolic","hybrid"),("hybrid","symbolic"),("symbolic","classical"),("classical","symbolic")):
    for fraction in (.25,.5,.75):POLS[f"{a}_{b}_{int(fraction*100)}"]=(a,b,fraction)

def shape(g):
    if isinstance(g,str):return (1,0,0,0,1)
    o,a,b=g;x,y=shape(a),shape(b)
    return (1+x[0]+y[0],x[1]+y[1]+int(o=="O"),x[2]+y[2]+int(o=="A"),x[3]+y[3]+int(o=="I"),1+max(x[4],y[4]))

def solve(g,policy,cap,models,index):
    first,second,share=POLS[policy];nodes=0;learned_calls=0;quantum_rows=0
    p=None
    for role,limit in ((first,cap if second is None else max(1,int(cap*share))),(second,cap)):
        if role is None or nodes>=cap:break
        limit=min(cap-nodes,limit)
        if role=="symbolic":p,k=ind.symbolic_search(g,limit)
        else:
            rank,st=q.fast_rank(models[role]);r=m.solve(g,rank,index,cap=limit,recurrent=True,negative_check=False)
            p,k=r["proof"],r["nodes"];learned_calls+=1
            if role=="hybrid":quantum_rows+=st["scores"]
        nodes+=k
        if p is not None:
            if not ind.check_proof(g,p):raise ValueError("invalid proof")
            break
    if nodes>cap:raise ValueError("budget overflow")
    return p,nodes,learned_calls,quantum_rows

def evaluate(rows,selector,cap,models,index,terms=None):
    old={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    for k,v in old.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    index.mask.cache_clear();m.canonical.cache_clear();m.shape.cache_clear()
    out=[];start=time.perf_counter()
    try:
        for r in rows:
            g=r["formula"];start_row=time.perf_counter();pol=selector(g);p,nodes,calls,quantum=solve(g,pol,cap,models,index)
            if p is not None and not r["expected"]:raise ValueError("false proof")
            if p is not None and terms is not None:terms.append((g,p))
            out.append({"id":r["id"],"expected":r["expected"],"proved":p is not None,"nodes":nodes,"learned_calls":calls,"quantum_rows":quantum,"policy":pol,"seconds":time.perf_counter()-start_row})
    finally:
        for k,v in old.items():setattr(c,k,v)
    return summary(out,time.perf_counter()-start)
def summary(rows,seconds=None):
    return {"proved":sum(r["proved"] for r in rows),"nodes":sum(r["nodes"] for r in rows),"positive_nodes":sum(r["nodes"] for r in rows if r["expected"]),"quantum_rows":sum(r["quantum_rows"] for r in rows),"learned_calls":sum(r["learned_calls"] for r in rows),"seconds":seconds,"rows":rows}
def quality(r):return (r["proved"],-r["positive_nodes"],-r["nodes"],-r["quantum_rows"])
def select(rows,results):
    features=[shape(r["formula"]) for r in rows];keys=list(results)
    best=max(keys,key=lambda k:quality(results[k]));selected={"left":best,"right":best,"index":0,"threshold":0}
    bestq=quality(results[best])
    for i in range(len(features[0])):
        limits=sorted({x[i] for x in features})
        for cutoff in limits:
            mask=[x[i]<=cutoff for x in features]
            if min(sum(mask),len(mask)-sum(mask))<24:continue
            for a,b in itertools.product(keys,repeat=2):
                if a==b:continue
                rr=[results[a if z else b]["rows"][k] for k,z in enumerate(mask)]
                qq=quality(summary(rr))
                if qq>bestq:bestq=qq;selected={"left":a,"right":b,"index":i,"threshold":cutoff}
    return selected,bestq
def load(path):
    raw=Path(path).read_bytes();raw=gzip.decompress(raw) if Path(path).suffix==".gz" else raw
    return [{**r,"formula":ind.tuple_tree(r["formula"])} for r in json.loads(raw)]
def run(freshp):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    dev=load(q.ROOT/"benchmarks/data/stem-structural-stress-panel.json.gz");fresh=load(freshp)
    assert not {c.canonical_state((),r["formula"]) for r in dev}&{c.canonical_state((),r["formula"]) for r in fresh}
    memory=m.VerifiedMemory.load(q.ROOT/"benchmarks/data/stem-verified-memory.json");index=q.IndexedMemory(memory)
    models={}
    # Frozen same seed for hybrid and classical, chosen before fresh inspection.
    for role in ("hybrid","classical"):
        model,_=br.load(role,261264);models[role]=q.n.NativeRanker(model,role)
    out={"scope":"Depth-one structural router over registered search policies; training only on previously disclosed structural panel; equal node cap; fresh independently certified test; immutable proofs","policies":POLS,"results":{}}
    for cap in (32,128):
        results={key:evaluate(dev,lambda g,key=key:key,cap,models,index) for key in POLS}
        selected,score=select(dev,results)
        print("selected",cap,selected,score,flush=True)
        def routed(g):return selected["left"] if shape(g)[selected["index"]]<=selected["threshold"] else selected["right"]
        arms={k:lambda g,k=k:k for k in ("symbolic","hybrid","classical")};arms["selected"]=routed
        result={}
        for key,sel in arms.items():
            runs=[evaluate(fresh,sel,cap,models,index) for _ in range(3)]
            result[key]={"runs":runs,"median_seconds":statistics.median(v["seconds"] for v in runs)}
            print("fresh",cap,key,runs[0]["proved"],runs[0]["positive_nodes"],runs[0]["quantum_rows"],result[key]["median_seconds"],flush=True)
        out["results"][str(cap)]={"development":results,"selected":selected,"selected_score":score,"fresh":result}
    return out
def replay(receipt,freshp,lean):
    saved=json.loads(receipt.read_text());fresh=load(freshp)
    memory=m.VerifiedMemory.load(q.ROOT/"benchmarks/data/stem-verified-memory.json");index=q.IndexedMemory(memory)
    models={}
    for role in ("hybrid","classical"):
        model,_=br.load(role,261264);models[role]=q.n.NativeRanker(model,role)
    proofs={}
    for cap,data in saved["results"].items():
        rule=data["selected"]
        def route(g):return rule["left"] if shape(g)[rule["index"]]<=rule["threshold"] else rule["right"]
        terms=[];result=evaluate(fresh,route,int(cap),models,index,terms)
        old=data["fresh"]["selected"]["runs"][0]
        exact=lambda r:[(x["id"],x["proved"],x["nodes"],x["quantum_rows"],x["policy"]) for x in r["rows"]]
        if exact(result)!=exact(old):raise ValueError("selected router replay mismatch")
        proofs[f"selected_cap_{cap}"]={"heldout":terms}
    return t.export_lean(proofs,lean)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fresh",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--replay-lean",type=Path);a=p.parse_args()
    if a.replay_lean:print("replayed Lean declarations",replay(a.out,a.fresh,a.replay_lean))
    else:a.out.write_text(json.dumps(run(a.fresh),indent=2)+"\n")
