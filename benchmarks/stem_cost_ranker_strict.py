"""Third independent panel, disjoint even under alpha-renaming from prior panels."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_theorem_profiles as old

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);r=json.loads(a.receipt.read_text());parts=t.dataset();first=c.fresh(parts);second=c.fresh(parts,261266,first);fresh=c.fresh(parts,261268,first+second,True)
    prior={c.canonical_state((),v[0]) for k in ("train","validation","test") for v in parts[k]}|{c.canonical_state((),f) for f in first+second}
    sig={c.canonical_state((),f) for f in fresh}
    assert len(sig)==120 and not prior&sig
    result={"scope":"Third fresh formula panel with 120 alpha-distinct theorem shapes, disjoint under alpha-renaming from original training/validation/test and both previous fresh panels. No retraining. Same 128 node cap, independent proof checker and Lean export.","fresh_sha256":hashlib.sha256(json.dumps(fresh).encode()).hexdigest(),"alpha_distinct":len(sig),"alpha_overlap_with_prior":len(prior&sig),"seeds":{}}
    proofs={"structural":{"heldout":[]},"heuristic":{"heldout":[]}}
    result["structural"]=c.panel(fresh,old.heuristic,128,proofs["structural"]["heldout"]);result["heuristic"]=c.panel(fresh,c.heuristic,128,proofs["heuristic"]["heldout"])
    for seed,arms in r["seeds"].items():
        result["seeds"][seed]={}
        for mode,run in arms.items():
            m=c.Model(mode,r["feature_dims"])
            with np.load(run["checkpoint"]) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            key=f"{mode}-{seed}";proofs[key]={"heldout":[]};rank,_=c.scorer(m,True)
            result["seeds"][seed][mode]=c.panel(fresh,rank,128,proofs[key]["heldout"])
    result["lean_theorems_exported"]=t.export_lean(proofs,a.lean_out)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
