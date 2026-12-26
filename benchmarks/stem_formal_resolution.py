"""Finite propositional resolution proof traces using learned Boolean cells."""
import argparse,hashlib,itertools,json,random
from pathlib import Path
import numpy as np
import torch
import stem_proof_composition as c

def valid_clause(cl,n):
    a,b=cl;return 0<=a<1<<n and 0<=b<1<<n and not(a&b)
def witness(clauses,n):
    for x in range(1<<n):
        if all((a&x) or (b&(~x)&((1<<n)-1)) for a,b in clauses):return x
    return None

def learned_sat(clauses,n,learn):
    for x in range(1<<n):
        good=1
        for a,b in clauses:
            sat=0
            for i in range(n):
                if a>>i&1:sat=learn.gate("or",sat,(x>>i)&1)
                if b>>i&1:sat=learn.gate("or",sat,learn.gate("not",(x>>i)&1))
            good=learn.gate("and",good,sat)
        if good:return x
    return None

def learned_union(a,b,n,learn):
    return sum(learn.gate("or",a>>i&1,b>>i&1)<<i for i in range(n))
def resolve(clauses,n,learn):
    """Bounded closure; resolve complementary pivot, proof trace as explicit DAG."""
    nodes=list(clauses);seen={q:i for i,q in enumerate(nodes)};steps=[]
    if (0,0) in seen:return {"steps":steps,"empty":seen[(0,0)]}
    i=0
    while i<len(nodes):
        for j in range(i):
            a,b=nodes[i];c,d=nodes[j];pivots=(a&d)|(b&c)
            for k in range(n):
                bit=1<<k
                if not pivots&bit:continue
                q=(learned_union(a,c,n,learn)&~bit,learned_union(b,d,n,learn)&~bit)
                if q[0]&q[1] or q in seen:continue
                seen[q]=len(nodes);nodes.append(q);steps.append([i,j,k,list(q)])
                if q==(0,0):return {"steps":steps,"empty":seen[q]}
        i+=1
        if len(nodes)>3**n:return None
    return None

def verify(clauses,n,proof):
    if proof is None or any(not valid_clause(q,n) for q in clauses):return False
    nodes=list(clauses)
    try:
        for i,j,k,q in proof["steps"]:
            if not (0<=i<len(nodes) and 0<=j<len(nodes) and i!=j and 0<=k<n):return False
            a,b=nodes[i];c,d=nodes[j];bit=1<<k
            if not ((a&d&bit) or (b&c&bit)):return False
            exact=((a|c)&~bit,(b|d)&~bit)
            if tuple(q)!=exact or not valid_clause(exact,n):return False
            nodes.append(exact)
        idx=proof["empty"];return 0<=idx<len(nodes) and nodes[idx]==(0,0)
    except (TypeError,KeyError,ValueError,IndexError):return False

def verify_assignment(clauses,n,x):
    return type(x) is int and 0<=x<1<<n and all((a&x) or (b&(~x)&((1<<n)-1)) for a,b in clauses)

def panel():
    rng=random.Random(261257);out=[];seen=set()
    for n in (3,4):
        count=[0,0]
        while min(count)<24:
            clauses=[]
            for _ in range(rng.randint(6,14)):
                vars=rng.sample(range(n),rng.randint(1,min(3,n)));a=b=0
                for i in vars:
                    if rng.random()<.5:a|=1<<i
                    else:b|=1<<i
                clauses.append((a,b))
            cnf=tuple(sorted(set(clauses)));key=(n,cnf)
            if key in seen:continue
            satisfiable=witness(cnf,n) is not None;idx=int(satisfiable)
            if count[idx]>=24:continue
            count[idx]+=1;seen.add(key);out.append((n,cnf,satisfiable))
    return out

def run(learn):
    cases=panel();result={"unsat":0,"unsat_proved":0,"sat":0,"sat_witness_verified":0,"resolution_steps":0,"tamper_rejected":False,"example_proof":None}
    for n,clauses,sat in cases:
        got=learned_sat(clauses,n,learn)
        if sat:
            result["sat"]+=1;result["sat_witness_verified"]+=verify_assignment(clauses,n,got)
        else:
            result["unsat"]+=1
            if got is not None:continue
            proof=resolve(clauses,n,learn);ok=verify(clauses,n,proof);result["unsat_proved"]+=ok
            if ok:
                result["resolution_steps"]+=len(proof["steps"])
                if result["example_proof"] is None and proof["steps"]:
                    result["example_proof"]={"n":n,"clauses":clauses,"proof":proof}
                    corrupt=json.loads(json.dumps(proof));corrupt["steps"][0][3][0]^=1
                    result["tamper_rejected"]=not verify(clauses,n,corrupt)
    return result

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--receipt",type=Path,required=True);a.add_argument("--out",type=Path,required=True);v=a.parse_args()
    torch.set_num_threads(1);out={"scope":"Machine-checked propositional resolution in finite 3/4-variable CNF. Model-generated local Boolean table, bounded host closure search, explicit resolution DAG with independent checker; SAT assignment counterexamples verified. This is a restricted proof calculus, not Lean or general theorem proving.","seeds":{}}
    for seed,arms in json.loads(v.receipt.read_text())["seeds"].items():
        out["seeds"][seed]={}
        for mode,r in arms.items():
            m=c.Model(mode)
            with np.load(r["checkpoint"]) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            out["seeds"][seed][mode]=run(c.Learned(c.inferred(m)))
    v.out.write_text(json.dumps(out,indent=2)+"\n")
