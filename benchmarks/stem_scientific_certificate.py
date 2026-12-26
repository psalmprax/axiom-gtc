"""Verify recovered rational polynomial candidates using learned arithmetic cells."""
import argparse,hashlib,json,math,random
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import torch
import stem_learned_equation_search as learn
import stem_recurrent_extended as ext

POWERS={"1":(0,0),"x":(1,0),"z":(0,1),"x^2":(2,0),"z^2":(0,2),"x^3":(3,0),"x*z":(1,1)}

def rationalize(model):
    if model is None or any(t not in POWERS for t in model["features"]) or (model["denominator"] is not None and model["denominator"] not in POWERS):return None
    coeff=[Q(float(x)).limit_denominator(20) for x in model["params"]]
    if any(abs(float(q)-p)>1e-7 for q,p in zip(coeff,model["params"])):return None
    return coeff

def exact_value(model,coef,x,z):
    def term(n):
        a,b=POWERS[n];return x**a*z**b
    n=sum(q*term(t) for q,t in zip(coef,model["features"]))
    d=1 if model["denominator"] is None else 1+coef[-1]*term(model["denominator"])
    if not d:raise ValueError("pole")
    v=n/d if isinstance(n,Q) else Q(n,d)
    return (str(v.numerator),str(v.denominator))

def learned_values(add,prod,model,coef,points):
    scale=math.lcm(*[q.denominator for q in coef])
    atoms={}
    for name in set(model["features"]+[model["denominator"] or "1"]):
        a,b=POWERS[name];values=["1"]*len(points)
        for j,k in ((0,a),(1,b)):
            for _ in range(k):
                values=learn.operate(add,prod,[("*",v,str(p[j])) for v,p in zip(values,points)])
        atoms[name]=values
    numer=["0"]*len(points)
    for name,q in zip(model["features"],coef):
        const=str(q.numerator*(scale//q.denominator))
        term=learn.operate(add,prod,[("*",v,const) for v in atoms[name]])
        numer=learn.operate(add,prod,[("+",a,b) for a,b in zip(numer,term)])
    d=[str(scale)]*len(points)
    if model["denominator"] is not None:
        q=coef[-1];const=str(q.numerator*(scale//q.denominator))
        t=learn.operate(add,prod,[("*",v,const) for v in atoms[model["denominator"]]])
        d=learn.operate(add,prod,[("+",a,b) for a,b in zip(d,t)])
    if any(a is None or b is None or b=="0" for a,b in zip(numer,d)):return [None]*len(points)
    reduced=ext.normalize(add,[(a.lstrip("-"),b.lstrip("-")) for a,b in zip(numer,d)])
    return [None if r is None else (("-" if a.startswith("-")!=b.startswith("-") and r[0]!="0" else "")+r[0],r[1]) for a,b,r in zip(numer,d,reduced)]

def run(receipt):
    selected=[]
    for r in receipt["synthetic"]:
        if r["condition"]!="clean":continue
        model=r["arms"]["robust"]["model"];coef=rationalize(model)
        if coef is not None:selected.append((r,model,coef))
    rng=random.Random(261244);points=rng.sample([(x,z) for x in range(6) for z in range(6)],16)
    out={"scope":"Rationalized clean selected equations only. Coefficient arithmetic used for representation; learned hybrid/classical carry and product models evaluate polynomial terms and reduce fractions. Independent Fraction oracle compares predictions. No claim that noisy real coefficients are exact.","points":points,"selected_cases":[r["case"] for r,m,c in selected],"seeds":{}}
    for seed,prodseed in ((261229,261231),(261230,261232)):
        out["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            add=ext.load_model(mode,Path(f"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-{mode}-{seed}.npz"));prod=ext.load_model(mode,Path(f"benchmarks/data/stem-product-checkpoints/stem-product-{mode}-{prodseed}.npz"))
            runs=[]
            for row,model,coef in selected:
                truth=[exact_value(model,coef,*p) for p in points];got=learned_values(add,prod,model,coef,points)
                runs.append({"case":row["case"],"features":model["features"],"denominator":model["denominator"],"coefficients":[str(q) for q in coef],"exact":sum(a==b for a,b in zip(got,truth)),"points":len(points)})
            out["seeds"][str(seed)][mode]=runs
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.out.write_text(json.dumps(run(json.loads(a.receipt.read_text())),indent=2)+"\n")
