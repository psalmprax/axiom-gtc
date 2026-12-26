"""Order-invariant keyword curriculum: generic canonicalization, no task lookup."""
import argparse,hashlib,json
from pathlib import Path
import torch
import stem_advanced_curriculum as c

def canonical(row):
    prompt,answer,task,binding=row
    # Controlled keyword prompts expressly unordered; do not apply to natural language.
    i=prompt.index("given");j=prompt.index("solve")
    fields=prompt[i+1:j]
    pairs=sorted(zip(fields[::2],fields[1::2]),key=lambda q:q[1])
    p=prompt[:2]+sorted(prompt[2:i])+["given"]+[t for pair in pairs for t in pair]+["solve"]
    return (p,answer,task,binding)
def parts():
    return {k:list({tuple(canonical(row)[0]):canonical(row) for row in rows}.values()) for k,rows in c.dataset().items()}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    data=parts();c.EPOCHS=15
    results={"scope":"Controlled unordered keyword canonicalization only, generic sort of keyword tokens and role-binding pairs; no task-dependent rule lookup. De-duplicated training prompts and disjoint slot mappings, matched classical/quantum hybrid. Counterfactual audit identifies positional shortcut in raw pilot; this experiment tests representation fix, not arbitrary natural-language ordering or unseen task family.","canonicalized":True,"epochs":15,"sizes":{k:len(v) for k,v in data.items()},"data_sha256":hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),"seeds":{}}
    for seed in (261247,261248):
        results["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            results["seeds"][str(seed)][mode]=c.fit(mode,seed,data,a.checkpoint_dir);a.out.write_text(json.dumps(results,indent=2)+"\n")
