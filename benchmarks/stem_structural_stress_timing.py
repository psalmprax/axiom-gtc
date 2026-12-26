"""Matched per-result latency thresholds on frozen structural panel.

Same 2048 proof-node ceiling; latency is measured including checked search.
Late proofs are excluded from deadline-qualified counts. This is measured
response time, not an OS-enforced compute cancellation boundary.
"""
import argparse, functools, gzip, json, random, statistics, time
from pathlib import Path
import torch
import stem_structural_stress as s
import stem_independent_panel as ind
import stem_cost_ranker as c
import stem_native_ranker as n
import stem_verified_memory as m
import stem_bounded_weight_repair as br

THRESHOLDS=(.25,.5,1.,2.,5.,10.)
def run(panel):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    raw=panel.read_bytes();raw=gzip.decompress(raw) if panel.suffix==".gz" else raw
    rows=[{**r,"formula":ind.tuple_tree(r["formula"])} for r in json.loads(raw) if r["expected"]]
    memory=m.VerifiedMemory.load(s.ROOT/"benchmarks/data/stem-verified-memory.json");memory.prepare()
    models={}
    arms={"symbolic":("symbolic",None,1)}
    for mode in ("hybrid","classical"):
        for seed in br.SEEDS:
            model,_=br.load(mode,seed);models[(mode,seed)]=n.NativeRanker(model,mode)
            for kind in ("plain","memory"):
                key=f"{mode}_{seed}_{kind}";arms[key]=(key,None,1)
    orig={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    res={k:[] for k in arms}
    rng=random.Random(261312)
    for rep in range(3):
        keys=list(arms);rng.shuffle(keys);order=list(rows);rng.shuffle(order)
        for key in keys:
            for k,v in orig.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
            # Clear memoized canonical transformations between arms so the
            # second arm cannot inherit another arm's lookup cache.
            m.canonical.cache_clear();m.shape.cache_clear()
            rec=[]
            for row in order:
                start=time.perf_counter();p,nn=s.solve(row["formula"],arms[key],2048,models,memory);ms=(time.perf_counter()-start)*1000
                rec.append({"id":row["id"],"proved":p is not None,"nodes":nn,"ms":ms})
            value={"proved":sum(v["proved"] for v in rec),"nodes":sum(v["nodes"] for v in rec),"elapsed_ms":sum(v["ms"] for v in rec),"qualified":{str(x):sum(v["proved"] and v["ms"]<=x for v in rec) for x in THRESHOLDS},"rows":rec}
            res[key].append(value)
            print(rep,key,value["proved"],round(value["elapsed_ms"],2),value["qualified"],flush=True)
    for k,v in orig.items():setattr(c,k,v)
    return {"scope":"Same host, three interleaved repetitions, preloaded native models and frozen prepared memory; cold per-arm Python memoization; positive cases only; cap2048, latency acceptance thresholds (not interruption); no training/selection","thresholds_ms":THRESHOLDS,"results":{k:{"runs":v,"median_elapsed_ms":statistics.median(z["elapsed_ms"] for z in v),"median_qualified":{str(x):statistics.median(z["qualified"][str(x)] for z in v) for x in THRESHOLDS}} for k,v in res.items()}}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--panel",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.panel),indent=2)+"\n")
