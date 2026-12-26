"""Frozen hand-authored unseen panel vs real trained checkpoints, same budgets."""
from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import stem_cost_ranker as c
import stem_native_ranker as n
import stem_native_ranker_fresh as lazy
import stem_theorem_profiles as old
import stem_theorem_search as t
from stem_independent_panel import (
    PANEL_SHA256, check_proof, classical_countermodel, evaluate_ranker, evaluate_symbolic,
    infer_named, load_panel, unseen_panel, verify_panel,
)

D=Path(__file__).parent
SOURCE="164393113f130fb025f8f2312e7a29b3500d630f"
CHECKPOINTS={
    "hybrid_261264":"d5c5a443a3a3a01938023d595328e81b98b9c78ada0c295d1d4a0d245e4e797e",
    "hybrid_261265":"f57a6da45f48a7c676501afb03f5b7e8e6136425f9af6d71f9f8b50d7340903c",
    "classical_261264":"ec80a1bb53e836dc6348c76ec390d8ace0b1437f542577fc13b2bde074ea33fe",
    "classical_261265":"2c5c52c96d5c66c0d35014989b73e5ddf784bedbead5536ed7229087b2db8fde",
}


def require(ok,msg):
    if not ok:raise ValueError(msg)


def models():
    out={}
    for key,expected in CHECKPOINTS.items():
        mode,seed=key.split("_")
        path=D/"data/stem-cost-canonical-checkpoints"/f"stem-cost-{mode}-{seed}.npz"
        require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,"frozen model checkpoint mismatch")
        with np.load(path,allow_pickle=False) as arrays:
            model=c.Model(mode, arrays["body.0.weight"].shape[1])
            model.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        model.eval()
        out[key]=n.NativeRanker(model,mode)
    return out


def named_index(term,ctx=()):
    if isinstance(term,str):
        i=next(i for i in reversed(range(len(ctx))) if ctx[i][0]==term)
        return ("h",i)
    op,*a=term
    if op=="lam":return ("lam",a[1],named_index(a[2],ctx+((a[0],a[1]),)))
    if op in ("app","pair"):return (op,*(named_index(x,ctx) for x in a))
    if op in ("fst","snd"):return (op,named_index(a[0],ctx))
    if op=="inl":return (op,named_index(a[0],ctx),a[1])
    if op=="inr":return (op,a[0],named_index(a[1],ctx))
    if op=="absurd":return (op,a[0],named_index(a[1],ctx))
    if op=="case":
        # Independently typed by authored certificate verifier.
        ty=infer_named(a[0],ctx)
        return (op,named_index(a[0],ctx),named_index(a[2],ctx+((a[1],ty[1]),)),
                named_index(a[4],ctx+((a[3],ty[2]),)))
    raise ValueError(op)


def summary(report):
    return {k:v for k,v in report.items() if k!="rows"} | {
        "failed_positive_ids":[r["id"] for r in report["rows"] if r["expected"] and not r["proved"]],
        "proved_ids":[r["id"] for r in report["rows"] if r["proved"]],
        "deadline_overruns":sum(bool(r.get("deadline_overrun")) for r in report["rows"])}


def benchmark(out,lean_out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify=verify_panel()
    rows=unseen_panel()
    arms={"fixed_structural":None,"closure_symbolic":None,"independent_focused_symbolic":None,**models()}
    originals={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    def reset():
        for k,v in originals.items():setattr(c,k,v)
    def cold(key,rows,cap,seconds=None):
        reset()
        if key!="fixed_structural":
            for k,v in originals.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
        if key=="independent_focused_symbolic":
            report=evaluate_symbolic(node_cap=cap,seconds_cap=seconds,rows=rows)
            stats={}
        else:
            if key=="fixed_structural":rank,stats=old.heuristic,{}
            elif key=="closure_symbolic":rank,stats=c.heuristic,{}
            else:rank,stats=lazy.lazy_rank(arms[key])
            report=evaluate_ranker(rank,node_cap=cap,seconds_cap=seconds,rows=rows)
        reset()
        report.update(stats)
        return report
    result={"source_head":SOURCE,"panel_sha256":PANEL_SHA256,"verified_panel":verify,
            "unseen_cases":len(rows),"overlap_excluded_ids":["p26"],"model_sha256":CHECKPOINTS,
            "source_hashes":{name:hashlib.sha256((D/name).read_bytes()).hexdigest() for name in (
                "stem_theorem_search.py","stem_cost_ranker.py","stem_native_ranker.py","stem_native_ranker_fresh.py",
                "stem_independent_author.py","stem_independent_panel.py","stem_independent_overlap.json")},
            "classical_truth_table":{"classically_valid":sum(classical_countermodel(r["formula"]) is None for r in rows),
                "classical_counterexamples":[r["id"] for r in rows if classical_countermodel(r["formula"]) is not None],
                "not_constructive":sum(not r["expected"] and classical_countermodel(r["formula"]) is None for r in rows),
                "scope":"Exact Boolean truth table rejects classical counterexamples but cannot establish constructive validity."},
            "results":{}}
    proofsets={"authored":{"heldout":[]}}
    for r in load_panel():
        if r["expected"]:
            term=named_index(r["certificate"])
            require(check_proof(r["formula"],term),"named/deBruijn proof disagreement")
            proofsets["authored"]["heldout"].append((r["formula"],term))
    byid={r["id"]:r["formula"] for r in load_panel()}
    # Equal node cap timing, three cold interleaved repetitions; fixed node
    # expansion counts differ by calculus, so wall budget is separate.
    for cap in (32,128,512):
        runs={k:[] for k in arms}
        for rep in range(3):
            keys=list(arms);keys=keys[rep:]+keys[:rep]
            if rep%2:keys.reverse()
            for key in keys:
                report=cold(key,rows,cap)
                runs[key].append(summary(report))
                if rep==0 and cap==128:
                    proofsets[key]={"heldout":[(byid[x["id"]],x["term"]) for x in report["rows"] if x["proved"]]}
        result["results"][f"nodes_{cap}"]={k:{"runs":v,"median_seconds":statistics.median(r["seconds"] for r in v)} for k,v in runs.items()}
        out.write_text(json.dumps(result,indent=2)+"\n")
        print(cap,[(k,v[0]["proved"],v[0]["nodes"],round(statistics.median(r["seconds"] for r in v),4)) for k,v in runs.items()],flush=True)
    for seconds in (.002,.01):
        runs={k:[] for k in arms}
        for rep in range(3):
            keys=list(arms);keys=keys[rep:]+keys[:rep]
            if rep%2:keys.reverse()
            for key in keys:
                report=cold(key,rows,2048,seconds)
                runs[key].append(summary(report))
        result["results"][f"seconds_{seconds}"]={k:{"runs":v,"median_seconds":statistics.median(r["seconds"] for r in v)} for k,v in runs.items()}
        out.write_text(json.dumps(result,indent=2)+"\n")
        print(seconds,[(k,[r["proved"] for r in v],round(statistics.median(r["seconds"] for r in v),4)) for k,v in runs.items()],flush=True)
    result["stress_all_55_at_128"]={key:summary(cold(key,load_panel(),128)) for key in arms}
    # Separate untimed training trace state overlap audit for actual ranked
    # states. This does not claim semantic or feature-level disjointness.
    parts=t.dataset()
    seen={c.canonical_state(ctx,g) for k in ("train","validation") for f,index,term,tr in parts[k] for ctx,g,a in tr}
    result["ranked_state_overlap"]={}
    for key in CHECKPOINTS:
        visited=set()
        rank,_=lazy.lazy_rank(arms[key])
        def record(ctx,g,acts):
            if len(acts)>1:visited.add(c.canonical_state(ctx,g))
            return rank(ctx,g,acts)
        evaluate_ranker(record,node_cap=128,rows=rows)
        result["ranked_state_overlap"][key]={"unique_alpha_context_goal_states_with_multiple_actions":len(visited),
            "overlap_training_validation_trace_states":len(visited&seen)}
    result["lean_declarations_exported_not_yet_kernel_checked"]=t.export_lean(proofsets,lean_out)
    result["proof_export_sha256"]=hashlib.sha256(lean_out.read_bytes()).hexdigest()
    result["scope"]="Explicit independently authored formula families, no model-based case selection or retraining. Exact named proof and deBruijn proof kernels, explicit monotone Kripke negative witnesses. Unseen means whole-formula alpha-disjoint against known training/validation, historical test/controls and five prior panels, not semantic/pretraining or subgoal-state disjoint. Node budgets are matched per goal; symbolic baseline uses a different focused calculus so wall cap separately measured. Wall cap discards late search terms; may overshoot one noninterruptible scoring step. Source checkpoint initialization excluded; CPU timings exploratory."
    out.write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--lean-out",type=Path,required=True)
    a=p.parse_args()
    benchmark(a.out,a.lean_out)
