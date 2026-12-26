"""Neural-guided bounded counterexample search with an explicit exact fallback."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
import torch
import stem_proof_domains as p

def prioritized(seq,first):
    seq=list(seq)
    return ([first]+[x for x in seq if x!=first]) if first in seq else seq

def algebra(t,proposal):
    n=len(t);hint=None
    try:
        if len(proposal)==5 and proposal[0]=="assoc_fail":hint=tuple(map(p.num,proposal[1:4]))
    except ValueError:pass
    count=0
    for a,b,c in prioritized(itertools.product(range(n),repeat=3),hint):
        count+=1
        if t[t[a][b]][c]!=t[a][t[b][c]]:return ["assoc_fail",p.v(a),p.v(b),p.v(c),p.EOS],count
    # After the complete associativity check, exact identity/inverse certificate.
    ids=[e for e in range(n) if all(t[e][a]==t[a][e]==a for a in range(n))]
    if not ids:return ["no_id",p.EOS],count
    e=ids[0]
    for a in range(n):
        if not any(t[a][b]==t[b][a]==e for b in range(n)):return ["inverse_fail",p.v(e),p.v(a),p.EOS],count
    return ["group_yes",p.v(e),p.EOS],count

def topology(f,proposal):
    ss=set(f);count=0;hint=None
    if 0 not in ss:return ["missing_empty",p.EOS],count
    if 15 not in ss:return ["missing_full",p.EOS],count
    try:
        if len(proposal)==4 and proposal[0] in ("union_fail","intersect_fail"):hint=tuple(map(p.num,proposal[1:3]))
    except ValueError:pass
    for a,b in prioritized(itertools.product(sorted(ss),repeat=2),hint):
        count+=1
        if a|b not in ss:return ["union_fail",p.v(a),p.v(b),p.EOS],count
        if a&b not in ss:return ["intersect_fail",p.v(a),p.v(b),p.EOS],count
    return ["topology_yes",p.EOS],count

def logic(t,proposal):
    hint=[]
    try:
        if len(proposal)==4 and proposal[0]=="contingent":hint=[p.num(x) for x in proposal[1:3] if 0<=p.num(x)<8]
    except ValueError:pass
    order=list(dict.fromkeys(hint+list(range(8))));yes=None;no=None;count=0
    for i in order:
        count+=1
        if p.truth_eval(t,i):yes=i
        else:no=i
        if yes is not None and no is not None:return ["contingent",p.v(yes),p.v(no),p.EOS],count
    return (["tautology",p.EOS] if no is None else ["contradiction",p.EOS]),count

def search(row,hint):
    domain=row[2];obj=row[3]
    if domain=="algebra":return algebra(obj,hint)
    if domain=="topology":return topology(obj,hint)
    if domain=="logic":return logic(obj,hint)
    # Exact constructive sequence proof and finite-dimensional norm witness.
    if domain=="analysis":return p.analysis_label(obj[0]),0
    if domain=="functional":return ["norm_bound",p.v(max(map(abs,obj))),p.EOS],0
    raise ValueError(domain)

def run(m,rows):
    start=time.perf_counter();raw=p.predict(m,rows);model_seconds=time.perf_counter()-start;stats={}
    for row,hint in zip(rows,raw):
        guided,gcost=search(row,hint);base,bcost=search(row,[])
        assert p.verify(row,guided) and p.verify(row,base)
        d=stats.setdefault(row[2],{"cases":0,"raw_verified":0,"repaired_verified":0,"guided_checks":0,"fixed_checks":0,"fallback_cases":0})
        good=p.verify(row,hint);d["cases"]+=1;d["raw_verified"]+=good;d["repaired_verified"]+=good or p.verify(row,guided);d["fallback_cases"]+=not good
        d["guided_checks"]+=gcost;d["fixed_checks"]+=bcost
    return {"model_inference_seconds":model_seconds,"domains":stats}

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--receipt",type=Path,required=True);a.add_argument("--out",type=Path,required=True);v=a.parse_args()
    torch.set_num_threads(1);rows=p.dataset()["test"];out={"scope":"Model proposes a finite certificate; exact checker rejects bad proposals, then explicit bounded witness search repairs them. Comparison counts include full guided vs fixed witness search even when raw proposal valid. Counts exclude model inference and identity/inverse costs; no runtime superiority implied.","seeds":{}}
    for seed,arms in json.loads(v.receipt.read_text())["seeds"].items():
        out["seeds"][seed]={}
        for mode,r in arms.items():
            m=p.Model(mode)
            with np.load(r["checkpoint"]) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            out["seeds"][seed][mode]=run(m,rows)
    v.out.write_text(json.dumps(out,indent=2)+"\n")
