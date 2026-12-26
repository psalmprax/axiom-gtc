"""Use learned digit arithmetic as candidate evaluator, with exact proof referee."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
import stem_equation_discovery as eq
import stem_recurrent_arithmetic as rec
import stem_recurrent_extended as ext

def split(s):return s.startswith("-"),s.lstrip("-")
def neg(s):return s[1:] if s.startswith("-") else ("-"+s if s!="0" else s)
def sign(s,negative):return None if s is None else ("-"+s if negative and s!="0" else s)

def operate(add,prod,requests):
    """Signed add, subtraction and multiplication; arithmetic digits learned."""
    out=[None]*len(requests)
    # Dispatch only; no arithmetic on operand values.
    for lo in range(0,len(requests),128):
        r=requests[lo:lo+128];plus=[];minus=[];mul=[]
        for i,(op,a,b) in enumerate(r):
            if a is None or b is None:continue
            if op=="-":b=neg(b);op="+"
            sa,x=split(a);sb,y=split(b)
            if op=="*":mul.append((i,x,y,sa!=sb))
            elif op=="+" and sa==sb:plus.append((i,x,y,sa))
            elif op=="+":minus.append((i,y,x,False) if sa else (i,x,y,False))
            else:raise ValueError("operator")
        for group,op in ((plus,"a"),(minus,"m")):
            if group:
                got=rec.recurrent(add,[(x,y) for i,x,y,n in group],op)
                for (i,x,y,n),v in zip(group,got):out[lo+i]=sign(v,n)
        if mul:
            got=ext.multiply(add,prod,[(x,y) for i,x,y,n in mul])
            for (i,x,y,n),v in zip(mul,got):out[lo+i]=sign(v,n)
    return out

def evaluate(add,prod,requests):
    """Evaluate every grammar program on provided coordinates via learned cells."""
    first=[];meta=[]
    for code,xyz in requests:
        a,b,c=(str(xyz[i]) for i in eq.PERMS[int(code[0])]);shape,o,p=code[1:]
        if shape=="a":first.append((o,a,b));meta.append((p,c,True))
        else:first.append((p,b,c));meta.append((o,a,False))
    result=operate(add,prod,first);second=[]
    for v,(op,t,left) in zip(result,meta):second.append((op,v,t) if left else (op,t,v))
    return operate(add,prod,second)

def search(add,prod,rows):
    # Precompute predictions for observed coordinates only, without observed outputs.
    points=sorted({xyz for row in rows for xyz,v in row[3]})
    requests=[(c,x) for c in eq.CODES for x in points]
    t=time.perf_counter();learned=evaluate(add,prod,requests);elapsed=time.perf_counter()-t
    table=dict(zip(requests,learned))
    # Independent verifier evaluates the exact polynomial, never changes predictions.
    mismatch=sum(v!=str(eq.poly_value(eq.GRAMMAR[c],x)) for (c,x),v in table.items())
    report={"candidate_value_evaluations":len(requests),"learned_value_mismatches":mismatch,"learned_compute_seconds":elapsed,"categories":{}}
    for _,answer,cat,obs in rows:
        ss=[c for c in eq.CODES if all(table[c,x]==str(v) for x,v in obs)]
        candidate=ss[0] if len(ss)==1 else None
        verified=eq.verify(candidate,obs)
        d=report["categories"].setdefault(cat,{"cases":0,"correct_selection_or_abstention":0,"verified_accept":0,"oracle_unique":0})
        d["cases"]+=1;d["correct_selection_or_abstention"]+=(candidate or "?")==answer[:-1];d["verified_accept"]+=verified is not None;d["oracle_unique"]+=len(eq.compatible(obs))==1
    # Out-of-grid check: signed coordinates never used as observation keys.
    signed=[(-7,12,3),(15,-4,9),(-3,-8,-2),(0,17,-10)]
    larger=[(c,x) for c in eq.CODES for x in signed]
    out=evaluate(add,prod,larger)
    report["signed_out_of_grid_exact"]=sum(v==str(eq.poly_value(eq.GRAMMAR[c],x)) for (c,x),v in zip(larger,out));report["signed_out_of_grid_cases"]=len(larger)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=eq.dataset()["test"]
    results={"scope":"Learned carry/product models evaluate bounded candidate grammar, including heldout equation classes, then independent exact polynomial referee. Host enumerates candidate programs and caches values by coordinate; no oracle values used in predictions. Exact enumeration baseline solves same grammar; repeated query cache is not evidence of quantum advantage.","seeds":{}}
    for seed,prodseed in ((261229,261231),(261230,261232)):
        results["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            carry=Path(f"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-{mode}-{seed}.npz")
            prod=Path(f"benchmarks/data/stem-product-checkpoints/stem-product-{mode}-{prodseed}.npz")
            r=search(ext.load_model(mode,carry),ext.load_model(mode,prod),rows);r["carry_sha256"]=hashlib.sha256(carry.read_bytes()).hexdigest();r["product_sha256"]=hashlib.sha256(prod.read_bytes()).hexdigest()
            results["seeds"][str(seed)][mode]=r
    a.out.write_text(json.dumps(results,indent=2)+"\n")
