"""Re-run the prior positional rankers on the same strict held-out theorem panel."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_theorem_profiles as old

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);parts=t.dataset();first=c.fresh(parts);second=c.fresh(parts,261266,first);fresh=c.fresh(parts,261268,first+second,True)
    result={"scope":"Historical positional Ranker checkpoints, unchanged, same strict alpha-disjoint test as candidate-conditioned model. Re-evaluated with equivalent rollout search and 128-node cap. No retraining.","seeds":{}};proofs={}
    for seed in (261260,261261):
        result["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            path=Path(f"benchmarks/data/stem-theorem-checkpoints/stem-theorem-{mode}-{seed}.npz");m=t.Ranker(mode)
            with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            m.eval();rank,_=t.scorer(m);key=f"old-{mode}-{seed}";proofs[key]={"heldout":[]}
            result["seeds"][str(seed)][mode]={"pure":c.panel(fresh,rank,128),"guarded":c.panel(fresh,old.guarded(rank),128,proofs[key]["heldout"])}
    result["lean_theorems_exported"]=t.export_lean(proofs,a.lean_out);a.out.write_text(json.dumps(result,indent=2)+"\n")
