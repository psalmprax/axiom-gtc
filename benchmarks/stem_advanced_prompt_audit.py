"""Diagnose held-out keyword-order failures without changing model weights."""
import argparse,collections,json
from pathlib import Path
import numpy as np
import torch
import stem_advanced_curriculum as c

def rephrase(rows,order):
    out=[]
    for prompt,answer,task,binding in rows:
        words=prompt[2:5]
        out.append((prompt[:2]+[words[i] for i in order]+prompt[5:],answer,task,binding))
    return out

def audit(m,rows):
    # Test order (2,1,0) relative to original; reverse restores a training order.
    result={}
    for name,p in (("heldout",rows),("reverse_keywords",rephrase(rows,(2,1,0))),("rotate_keywords",rephrase(rows,(1,0,2)))):
        preds=c.predict(m,p);stats={}
        for row,guess in zip(p,preds):
            _,ans,task,_=row
            v=stats.setdefault(task,{"n":0,"correct":0,"predictions":collections.Counter()})
            v["n"]+=1;v["correct"]+=guess==ans;v["predictions"][" ".join(guess)]+=1
        result[name]=stats
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);result={"scope":"Diagnostic counterfactual, generic reversal restores one original training keyword order on this controlled dataset. Does not prove arbitrary natural language is order-invariant.","seeds":{}}
    rows=c.dataset()["test"]
    for seed,arms in json.loads(a.receipt.read_text())["seeds"].items():
        result["seeds"][seed]={}
        for mode,run in arms.items():
            m=c.PlanTransformer(mode)
            with np.load(run["checkpoint"]) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
            result["seeds"][seed][mode]=audit(m,rows)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
