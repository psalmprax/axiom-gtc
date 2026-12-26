"""Paper-informed bounded ASGM adaptation: structural diversity and failure memory.

No source self-rewrites, no arbitrary role invention, immutable verifier and
registered role permissions. The archive evolves only declarative workflows.
"""
import argparse,hashlib,json,math,random,itertools,statistics
from pathlib import Path
import torch
import stem_workflow_evolution as w
import stem_integrated_proof_benchmark as integrated
import stem_verified_memory_benchmark as mb
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_verified_memory as m
import stem_independent_panel as ind
ROOT=Path(__file__).resolve().parents[1]
SEED=261307
GRANTS={"symbolic":{"typed_search"},"hybrid":{"native_hybrid_rank","typed_search"},"classical":{"native_classical_rank","typed_search"},"memory":{"frozen_checked_replay"},"verifier":{"independent_typecheck"},"refuter":{"bounded_kripke"}}
def fingerprint(config,result):
    roles={config.first,"verifier","refuter"}
    if config.fallback!="none":roles.add(config.fallback)
    if config.memory:roles.add("memory")
    grants={(r,g) for r in roles for g in GRANTS[r]}
    edges=set()
    for row in result["rows"]:
        a=row["attempts"]
        edges.update(zip(a,a[1:]))
        if a:edges.add((a[-1],"verifier" if row["status"]=="proved" else "refuter"))
    return (roles,grants,edges)
def distance(a,b):
    def jd(x,y):return 1-len(x&y)/len(x|y) if x|y else 0.
    return sum(jd(x,y) for x,y in zip(a,b))/3
def label(r):
    if r["abstained"]:return "unresolved_goal"
    if r["nodes"]>3*r["proved"]:return "search_cost"
    return "efficient"
def metrics(r):
    return {k:v for k,v in r.items() if k!="rows"}
def choose_parent(archive,rng):
    fps=[x["fp"] for x in archive];weights=[]
    for i,x in enumerate(archive):
        nov=min((distance(fps[i],f0) for j,f0 in enumerate(fps) if i!=j),default=1.)
        v=x["result"];accuracy=(v["proved"]+v["refuted"])/v["cases"];sig=1/(1+math.exp(-10*(accuracy-.5)))
        weights.append(sig/(1+x["children"])*(1+nov))
    return rng.choices(archive,weights=weights,k=1)[0],weights
def build_dev(mem):
    panel=ind.load_panel();excl={r["id"] for r in panel if m.canonical((),r["formula"])[0] in mem.root_keys()}|{"p26"}
    test=tuple(r for r in panel if r["id"] not in excl);used={c.canonical_state((),r["formula"]) for r in test};dev=[];parts=t.dataset()
    for i,(g,*_) in enumerate(parts["validation"]):
        k=c.canonical_state((),g)
        if k not in used:used.add(k);dev.append({"id":f"v{i}","formula":g,"expected":True})
    for i,g in enumerate(parts["negative"]):
        k=c.canonical_state((),g)
        if k in used:continue
        model,_=integrated.countermodel(g)
        if model is not None:used.add(k);dev.append({"id":f"n{i}","formula":g,"expected":False})
        if sum(not r["expected"] for r in dev)>=16:break
    return dev,test,parts
def build_fresh(parts,mem,test):
    prior=[]
    for i,seed in enumerate((261264,261266,261268,261270,261272)):
        prior+=c.fresh(parts,seed,prior,i>=2)
    panels,_=mb.new_panels(parts,mem);prior+=sum((list(v) for v in panels.values()),[])
    prior+=[r["formula"] for r in ind.load_panel()]
    fresh=c.fresh(parts,261308,prior,True)
    prior_keys={c.canonical_state((),g) for g in prior+[v[0] for k in ("train","validation","test") for v in parts[k]]}
    sig={c.canonical_state((),g) for g in fresh};assert len(sig)==120 and not sig&prior_keys
    rows=[{"id":f"fresh{i}","formula":g,"expected":True} for i,g in enumerate(fresh) if m.canonical((),g)[0] not in mem.root_keys()]
    # Negative controls are the *previously disclosed* independent negatives,
    # reported separately from the fresh positive set.
    rows.extend({"id":"regression_"+r["id"],"formula":r["formula"],"expected":False} for r in test if not r["expected"])
    return rows,len(fresh)-sum(r["expected"] for r in rows),len(prior_keys)
def spec(wf,donor,history,rng,diagnosis):
    x=w.asdict(wf);d=w.asdict(donor) if donor is not None else x
    # Prefer successful categories under same failure, but retain mutation diversity.
    possible=["first","fallback","memory","first_budget"]
    cat={"first":"role","fallback":"role_schedule","memory":"role","first_budget":"schedule"}
    prior={k:0 for k in possible}
    for a in history:
        if a.get("diagnosis")==diagnosis and a.get("outcome")=="improved":prior[a["field"]]+=1
    field=rng.choices(possible,weights=[1+prior[k]+(2 if diagnosis=="search_cost" and k=="memory" else 0) for k in possible],k=1)[0]
    if donor is not None and d[field]!=x[field] and rng.random()<.7:x[field]=d[field]
    elif field=="first":x[field]=rng.choice(w.ROLES)
    elif field=="fallback":x[field]=rng.choice(("none",*w.ROLES))
    elif field=="memory":x[field]=not x[field]
    else:x[field]=rng.choice((8,16,24,32))
    if x["fallback"]==x["first"]:x["fallback"]="none"
    if x["fallback"]=="none":x["first_budget"]=w.BUDGET
    else:x["first_budget"]=min(24,x["first_budget"])
    return w.Workflow(**x).validate(),field,cat[field]
def run(work,leanout=None):
    work.mkdir(parents=True,exist_ok=True)
    mem=integrated.train_memory(work/"train-proof-memory.json");native={k:integrated.native(k)[0] for k in ("hybrid","classical")}
    dev,test,parts=build_dev(mem);rng=random.Random(SEED);archive=[];history=[];seen=set()
    def trial(config,parent=None,donor=None,entry=None):
        config.validate()
        if config in seen:
            if entry is not None:history.append({**entry,"candidate":w.asdict(config),"outcome":"rejected_duplicate"})
            return
        r=w.evaluate(config,dev,native,mem);node={"id":len(archive),"config":config,"result":r,"fp":fingerprint(config,r),"label":label(r),"children":0,"parent":None if parent is None else parent["id"]}
        archive.append(node);seen.add(config)
        outcome="seed" if parent is None else "improved" if w.quality(r)>w.quality(parent["result"]) else "regressed" if w.quality(r)<w.quality(parent["result"]) else "neutral"
        if parent is not None:parent["children"]+=1
        history.append({**(entry or {}),"id":node["id"],"candidate":w.asdict(config),"outcome":outcome,"metrics":metrics(r)})
        print("asgm node",node["id"],w.asdict(config),outcome,w.quality(r),flush=True)
    seeds=[w.Workflow("hybrid"),w.Workflow("classical"),w.Workflow("symbolic"),w.Workflow("hybrid",memory=True),w.Workflow("symbolic",memory=True)]
    for s in seeds:trial(s)
    for attempt in range(160):
        if len(archive)>=15:break
        p,weights=choose_parent(archive,rng)
        # Evolution group contains structurally different systems with same diagnosed failure category.
        group=[q for q in archive if q["id"]!=p["id"] and q["label"]==p["label"] and distance(p["fp"],q["fp"])>0]
        group.sort(key=lambda q: .5*(q["result"]["proved"]+q["result"]["refuted"])/q["result"]["cases"]+.5*distance(p["fp"],q["fp"]),reverse=True)
        donor=group[0] if group else None
        cand,field,kind=spec(p["config"],donor["config"] if donor else None,history,rng,p["label"])
        entry={"attempt":attempt,"parent":p["id"],"group_ids":[q["id"] for q in group[:3]],"donor":donor["id"] if donor else None,"diagnosis":p["label"],"field":field,"category":kind,"parent_weight":weights[p["id"]]}
        trial(cand,p,donor,entry)
    selected=max(archive,key=lambda q:w.quality(q["result"]))
    config=selected["config"];path=work/"asgm-selected-workflow.json";path.write_text(json.dumps(w.asdict(config),indent=2)+"\n")
    # Only now generate and evaluate new strict positive panel; regression independent panel is also retained.
    fresh,omitted,prior_count=build_fresh(parts,mem,test)
    v1=w.Workflow(**json.loads((ROOT/"benchmarks/data/stem-integrated-selected-workflow.json").read_text()))
    outcomes={};proofs={}
    for name,wf in (("seed_hybrid",seeds[0]),("seed_classical",seeds[1]),("focused_symbolic",seeds[2]),("v1_archive",v1),("asgm_diverse",config)):
        outcomes[name]={}
        for label0,rows in (("authored_regression",test),("fresh_alpha_disjoint",fresh)):
            rr=w.evaluate(wf,rows,native,mem,collect=True)
            outcomes[name][label0]=rr
            proofs[name+"_"+label0]={"heldout":[(r["formula"],v["proof"]) for r,v in zip(rows,rr["rows"]) if v.get("proof") is not None]}
            print(name,label0,rr["proved"],rr["refuted"],rr["nodes"],rr["seconds"],flush=True)
    count=t.export_lean(proofs,leanout) if leanout else 0
    return {"scope":"Paper-informed bounded policy archive; same 15 evaluated workflows and development problem set as V1; explicit structural fingerprint, diversity and child count weighted parent selection, failure label groups, append-only attempt log, cross-lineage donor, immutable role registry and verifier. Not ASGM full source-editing replication. Authored panel reused regression; fresh positives alpha-disjoint from known train/val/test and prior synthetic/independent panels, negative controls reused separately.","paper":"https://arxiv.org/html/2612.12732v1","dev_cases":len(dev),"dev_positive":sum(r["expected"] for r in dev),"scored_nodes":len(archive),"attempts":len(history),"fresh_positive_cases":sum(r["expected"] for r in fresh),"fresh_memory_root_overlap_excluded":omitted,"fresh_prior_alpha_classes":prior_count,"fresh_formulas":[r["formula"] for r in fresh if r["expected"]],"protected_role_grants":{k:sorted(v) for k,v in GRANTS.items()},"selected":w.asdict(config),"selected_id":selected["id"],"selected_validation":metrics(selected["result"]),"archive":[{"id":q["id"],"workflow":w.asdict(q["config"]),"parent":q["parent"],"children":q["children"],"diagnosis":q["label"],"fingerprint":[sorted(map(str,v)) for v in q["fp"]],"validation":metrics(q["result"])} for q in archive],"evolution_memory":history,"outcomes":outcomes,"lean_theorem_declarations":count}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--work",required=True,type=Path);p.add_argument("--lean-out",type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a.out.write_text(json.dumps(run(a.work,a.lean_out),indent=2)+"\n")
