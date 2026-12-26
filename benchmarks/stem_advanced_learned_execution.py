"""Execute predicted STEM plans through trained digit models, then verify."""
import argparse,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
import stem_advanced_curriculum as c
import stem_learned_equation_search as signed
import stem_recurrent_extended as ext

def norm(add,n,d):
    if n is None or d is None or d=="0":return None
    if d=="1":return (n,"1")
    if n=="0":return ("0","1")
    negative=n.startswith("-")!=d.startswith("-")
    r=ext.normalize(add,[(n.lstrip("-"),d.lstrip("-"))])[0]
    return None if r is None else (("-" if negative and r[0]!="0" else "")+r[0],r[1])
def op(add,prod,o,a,b):
    if a is None or b is None:return None
    an,ad=a;bn,bd=b
    def cell(o,x,y):return signed.operate(add,prod,[(o,x,y)])[0]
    if o in ("+","-") and ad==bd=="1":
        v=cell(o,an,bn);return None if v is None else (v,"1")
    if o in ("+","-"):
        left=cell("*",an,bd);right=cell("*",bn,ad)
        return norm(add,cell(o,left,right),cell("*",ad,bd))
    if o=="*":return norm(add,cell("*",an,bn),cell("*",ad,bd))
    if o=="/":return norm(add,cell("*",an,bd),cell("*",ad,bn))
    if o=="pow":
        if bd!="1" or bn.startswith("-") or int(bn)>8:return None
        r=("1","1")
        for _ in range(int(bn)):
            r=op(add,prod,"*",r,a)
            if r is None:return None
        return r
    if o in ("mod","gcd"):
        if ad!=bd or ad!="1" or an.startswith("-") or bn.startswith("-") or bn=="0":return None
        if o=="mod":
            d=ext.divide(add,[(an,bn)])[0];return None if d is None else (d[1],"1")
        for _ in range(128):
            if bn=="0":return (an,"1")
            d=ext.divide(add,[(an,bn)])[0]
            if d is None:return None
            an,bn=bn,d[1]
    return None

def execute(plan,roles,add,prod):
    if not plan or plan[-1]!="EOS" or len(plan)>20:return None
    stack=[]
    for t in plan[:-1]:
        if t in roles:stack.append((str(roles[t]),"1"));continue
        if t in ("0","1","2","3","4"):stack.append((t,"1"));continue
        if t not in c.OPS or len(stack)<2:return None
        b,a=stack.pop(),stack.pop();v=op(add,prod,t,a,b)
        if v is None or any(len(s)>40 for s in v):return None
        stack.append(v)
    return stack[0] if len(stack)==1 else None

def run(receipt):
    rows=c.dataset()["test"]
    if receipt.get("canonicalized"):
        import stem_advanced_canonical as normalized
        rows=[normalized.canonical(r) for r in rows]
    selected=[];seen=set()
    for r in rows:
        if r[2] not in seen:seen.add(r[2]);selected.append(r)
    rng=random.Random(261249);values=[c.values(r[2],rng,large=True) for r in selected]
    results={"scope":"Predicted plans on predetermined first test prompt per task. Arithmetic performed by separately trained carry and product hybrid/classical models, exact rational composition. Independent formula reference used only after execution; no canonical plan fallback, wrong plans counted.","tasks":len(selected),"seeds":{}}
    for seed,arms in receipt["seeds"].items():
        results["seeds"][seed]={}
        carry_seed=261229 if int(seed)==261247 else 261230;prod_seed=261231 if int(seed)==261247 else 261232
        for mode,a in arms.items():
            path=Path(a["checkpoint"]);m=c.PlanTransformer(mode)
            with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            add=ext.load_model(mode,Path(f"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-{mode}-{carry_seed}.npz"))
            prod=ext.load_model(mode,Path(f"benchmarks/data/stem-product-checkpoints/stem-product-{mode}-{prod_seed}.npz"))
            rows_out=[]
            for row,plan,v in zip(selected,c.predict(m,selected),values):
                bound=c.bind_values(row[0],{row[3][k]:value for k,value in v.items()});got=execute(plan,bound,add,prod);expected=c.reference(row[2],v);correct=got==(str(expected.numerator),str(expected.denominator))
                rows_out.append({"task":row[2],"domain":c.TASKS[row[2]]["domain"],"plan":plan,"roles":v,"expected":str(expected),"got":got,"exact":correct})
            results["seeds"][seed][mode]={"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"exact":sum(r["exact"] for r in rows_out),"abstained":sum(r["got"] is None for r in rows_out),"rows":rows_out}
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.out.write_text(json.dumps(run(json.loads(a.receipt.read_text())),indent=2)+"\n")
