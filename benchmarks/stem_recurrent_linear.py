"""Known-template ax+b=c: learned signed difference and reduced rational solve."""
import argparse,json,random
from fractions import Fraction
from pathlib import Path
import torch
import stem_recurrent_arithmetic as rec
import stem_recurrent_extended as ext

def solve(add,rows):
    if not 1<=len(rows)<=128 or any(len(r)!=3 or not all(ext.canonical(v) for v in r) for r in rows):raise ValueError("bounded unsigned a,b,c")
    live=[i for i,(a,b,c) in enumerate(rows) if a!="0"]
    result=[None]*len(rows)
    if not live:return result
    signed=rec.recurrent(add,[(rows[i][2],rows[i][1]) for i in live],"m")
    keep=[j for j,v in enumerate(signed) if v is not None]
    if not keep:return result
    for j,value in zip(keep,ext.normalize(add,[(signed[j].lstrip("-"),rows[live[j]][0]) for j in keep])):
        if value is not None:result[live[j]]=(("-" if signed[j].startswith("-") and value[0]!="0" else "")+value[0],value[1])
    return result

def panel(add):
    rng=random.Random(261234);rows=[tuple(str(rng.randrange(1,10**6)) for _ in range(3)) for _ in range(48)]
    rows += [("12","7","2"),("8","11","11"),("2","0","9"),("999999","1","999999")]
    truth=[]
    for a,b,c in rows:
        v=Fraction(int(c)-int(b),int(a));truth.append((str(v.numerator),str(v.denominator)))
    return {**ext.score(solve(add,rows),truth),"singular_abstained":solve(add,[("0","1","1"),("0","1","2")])==[None,None]}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    results={"scope":"Known linear equation template ax+b=c. Host selects inverse operation, learned cells supply arithmetic digits; the model does not autonomously discover equation or parse natural language. Singular a=0 cases explicitly abstain.","seeds":{}}
    for seed in (261229,261230):
        results["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            path=Path(f"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-{mode}-{seed}.npz")
            results["seeds"][str(seed)][mode]=panel(ext.load_model(mode,path))
    a.out.write_text(json.dumps(results,indent=2)+"\n")
