"""Equivalent opt-in proof ranking and memory lookup for the frozen STEM models.

Frozen verifier, rollout, weights and memory persisted format remain unchanged.
"""
import argparse, functools, gzip, hashlib, itertools, json, random, statistics, time
from pathlib import Path
import numpy as np
import torch
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_native_ranker as n
import stem_native_ranker_fresh as f
import stem_verified_memory as m
import stem_independent_panel as ind
import stem_structural_stress as stress
import stem_bounded_weight_repair as br

ROOT=Path(__file__).resolve().parents[1]
class IndexedMemory:
    """Immutable snapshot of the first 64 verified candidates for each goal.

    Premise membership is compiled into exact integer masks. Candidate order
    and first-occurrence hypothesis remapping exactly match the old lookup.
    """
    def __init__(self,source):
        source.prepare()
        ids={}
        for vals in source._index.values():
            for premises,_ in vals[:64]:
                for h in premises:
                    if h not in ids:ids[h]=len(ids)
        self.bits={h:1<<i for h,i in ids.items()}
        def mask(ctx):
            k=0
            for h in ctx:k|=self.bits.get(h,0)
            return k
        self.mask=functools.lru_cache(maxsize=8192)(mask)
        self.index={}
        for g,vals in source._index.items():
            self.index[g]=tuple((mask(c0),c0,p) for c0,p in vals[:64])
        # Counterexample replay delegates to the original validated snapshot.
        self._source=source
    def counterexample(self,g):return self._source.counterexample(g)
    def lookup(self,ctx,g):
        if g in ctx or t.FALSE in ctx:return None
        candidates=self.index.get(g)
        if candidates is None:return None
        mask=self.mask(ctx)
        for required,premises,pc in candidates:
            if required&mask!=required:continue
            pos={}
            for i,h in enumerate(ctx):pos.setdefault(h,i)
            p=m.remap(pc,{},tuple(pos[h] for h in premises),len(ctx))
            if t.infer(p,ctx)!=g:raise ValueError("invalid indexed weakened replay")
            return p
        return None

TYPE_ROWS={op:tuple(float(op==v) for v in c.TYPES) for op in c.TYPES}
def features_fast(ctx,g,action):
    """Same 59 numeric coordinates; specialize the 0/1/2-child aggregates."""
    op,i=action;h=ctx[i] if i>=0 else None;ch=c.children(ctx,g,action)
    out=list(TYPE_ROWS[op])+c.facts(ctx,g)+(c.shape(h) if h is not None else [0.]*6)
    count=len(ch);total=0;closed=0;unclosed=0;child_facts=[]
    for cx,gx in ch:
        total+=c.size(gx);cl=c.closure(cx);present=gx in cl
        closed+=present;unclosed+=not present and t.FALSE not in cl
        child_facts.append(c.facts(cx,gx))
    out += [count/2,total/64,closed/2,unclosed/2]
    dim=len(c.facts(ctx,g))
    if count==0:out += [0.]*(2*dim)
    elif count==1:out += child_facts[0]+child_facts[0]
    elif count==2:
        a,b=child_facts;out += [(x+y)/2 for x,y in zip(a,b)]+[max(x,y) for x,y in zip(a,b)]
    else:raise ValueError("unsupported action arity")
    return out

def fast_rank(eval_fn,feature_cache=True):
    """Exact score memoization keyed by equal numeric feature vectors.

    Each distinct vector evaluated at most once in one bounded scorer.
    Stable ties and original tier ordering are preserved.
    """
    rankcache={};scorecache={};stats={"calls":0,"scores":0,"reused_scores":0}
    def rank(ctx,g,aa):
        aa=sorted(aa,key=c.tier)
        for tier,grp in itertools.groupby(aa,key=c.tier):
            group=tuple(grp)
            if tier==0 or len(group)==1:yield from group;continue
            key=(ctx,g,group)
            if key not in rankcache:
                vectors=[tuple(features_fast(ctx,g,a)) for a in group]
                if feature_cache:
                    missing=list(dict.fromkeys(v for v in vectors if v not in scorecache))
                    if missing:
                        scores=eval_fn(missing);stats["calls"]+=1;stats["scores"]+=len(missing)
                        # Cache is restricted to this scorer, tied to one immutable model.
                        scorecache.update(zip(missing,scores))
                    stats["reused_scores"]+=len(vectors)-len(missing)
                    scores=[scorecache[v] for v in vectors]
                else:scores=eval_fn(vectors);stats["calls"]+=1;stats["scores"]+=len(vectors)
                rankcache[key]=tuple(a for _,a in sorted(zip(scores,group),key=lambda q:-q[0]))
            yield from rankcache[key]
    return rank,stats

def run_rows(rows,mode,cap,model,memory,indexed,kind,proofs=None):
    old={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    for k,v in old.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    indexed.mask.cache_clear();m.canonical.cache_clear();m.shape.cache_clear()
    stats={"calls":0,"scores":0,"reused_scores":0};results=[];start=time.perf_counter()
    try:
        # Match prior benchmark: rank cache is fresh for each goal across arms.
        for r in rows:
            goal=r["formula"]
            if kind in ("base","indexed"):rank,st=f.lazy_rank(model)
            else:rank,st=fast_rank(model,feature_cache=kind=="all")
            start_case=time.perf_counter()
            res=m.solve(goal,rank,memory if kind=="base" else indexed,cap=cap,recurrent=True,negative_check=False)
            elapsed=time.perf_counter()-start_case;p=res["proof"]
            if p is not None:
                if not r["expected"] or not ind.check_proof(goal,p):raise ValueError("independent proof mismatch")
                if proofs is not None:proofs.append((goal,p))
            for k in stats:stats[k]+=st.get(k,0)
            results.append({"id":r["id"],"expected":r["expected"],"proved":p is not None,"nodes":res["nodes"],"hits":res["memory_hits"],"local_hits":res["local_hits"],"proof_hash":None if p is None else stress.digest(p),"seconds":elapsed})
    finally:
        for k,v in old.items():setattr(c,k,v)
    return {"proved":sum(r["proved"] for r in results),"nodes":sum(r["nodes"] for r in results),"positive_nodes":sum(r["nodes"] for r in results if r["expected"]),"seconds":time.perf_counter()-start,**stats,"rows":results}

def invariant(r):
    return [(v["id"],v["proved"],v["nodes"],v["hits"],v["local_hits"],v["proof_hash"]) for v in r["rows"]]

def run(out,lean):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    memory=m.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json")
    memory.prepare();start=time.perf_counter();index=IndexedMemory(memory);build=time.perf_counter()-start
    # Retrospective regression on structural stress. Separate fresh panel
    # generated after implementation using unchanged templates, disjoint roots.
    panel=json.loads(gzip.decompress((ROOT/"benchmarks/data/stem-structural-stress-panel.json.gz").read_bytes()))
    prior=[{**r,"formula":ind.tuple_tree(r["formula"])} for r in panel]
    known=stress.prior_keys(t.dataset(),memory)|{c.canonical_state((),r["formula"]) for r in prior}
    fresh=stress.make_panel(known,261314)
    out.write_text(json.dumps(fresh,indent=2)+"\n")
    models={};hashes={}
    for mode in ("hybrid","classical"):
        for seed in br.SEEDS:
            model,sha=br.load(mode,seed);key=f"{mode}_{seed}";models[key]=n.NativeRanker(model,mode);hashes[key]=sha
    report={"scope":"Exact opt-in acceleration, frozen models and independent verifier; paired cold per-goal rank caches; original structural panel regression plus alpha-disjoint fresh panel","index_build_seconds":build,"index_goals":len(index.index),"index_candidates":sum(map(len,index.index.values())),"premise_bits":len(index.bits),"frozen_checkpoint_sha256":hashes,"fresh_panel_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"results":{}}
    proofs={};rng=random.Random(261315)
    for panel_name,rows in (("regression",prior),("fresh",fresh)):
        report["results"][panel_name]={}
        for key,model in models.items():
            runs={kind:[] for kind in ("base","indexed","feature","all")}
            # Equal 32 and 128 caps; full 3 repetitions on fresh and regression.
            for cap in (32,128):
                runs={kind:[] for kind in runs}
                for rep in range(3):
                    kinds=list(runs);rng.shuffle(kinds)
                    for kind in kinds:
                        terms=[];v=run_rows(rows,key,cap,model,memory,index,kind,terms if rep==0 and cap==128 and kind=="all" else None)
                        runs[kind].append(v)
                        if rep==0 and cap==128 and kind=="all":
                            proofs[f"{panel_name}_{key}"]={"heldout":terms}
                    baseline=invariant(runs["base"][-1])
                    if any(invariant(runs[k][-1])!=baseline for k in runs):raise ValueError("proof/expansion/hit behavior changed")
                report["results"][panel_name].setdefault(key,{})[str(cap)]={k:{"runs":v,"median_seconds":statistics.median(x["seconds"] for x in v)} for k,v in runs.items()}
                print(panel_name,key,cap,[(k,v[0]["proved"],v[0]["nodes"],round(statistics.median(x["seconds"] for x in v),4),v[0]["scores"]) for k,v in runs.items()],flush=True)
    report["lean_declarations"]=t.export_lean(proofs,lean)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--panel",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.panel,a.lean_out),indent=2)+"\n")
