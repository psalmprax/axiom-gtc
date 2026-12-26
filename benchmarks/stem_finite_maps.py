"""Finite group homomorphism and topological continuity proof certificates."""
import argparse,json,random,itertools
from pathlib import Path
import numpy as np
import torch
import stem_proof_composition as c
import stem_proof_domains as p

def hom_certificate(a,b,f,learn):
    for i,j in itertools.product(range(len(a)),repeat=2):
        if not learn.eq(f[a[i][j]],b[f[i]][f[j]]):return ("counterexample",i,j)
    return ("homomorphism",)
def hom_verify(a,b,f,cert):
    if cert==("homomorphism",):return all(f[a[i][j]]==b[f[i]][f[j]] for i,j in itertools.product(range(len(a)),repeat=2))
    if len(cert)==3 and cert[0]=="counterexample":
        _,i,j=cert
        return 0<=i<len(a) and 0<=j<len(a) and f[a[i][j]]!=b[f[i]][f[j]]
    return False
def preimage(f,mask,learn):
    # Boolean membership supplied by learned bit operations.
    return sum(learn.gate("and",(mask>>f[i])&1,1)<<i for i in range(len(f)))
def continuous_certificate(src,dst,f,learn):
    for u in dst:
        if preimage(f,u,learn) not in src:return ("counterexample",u)
    return ("continuous",)
def continuity_verify(src,dst,f,cert):
    def exact(u):return sum(int(bool(u>>j&1))<<i for i,j in enumerate(f))
    if cert==("continuous",):return all(exact(u) in src for u in dst)
    if len(cert)==2 and cert[0]=="counterexample":return cert[1] in dst and exact(cert[1]) not in src
    return False
def transport(family,perm):
    return tuple(sorted(sum(((mask>>i)&1)<<perm[i] for i in range(4)) for mask in family))
def cases():
    rng=random.Random(261259);hom=[];top=[]
    for i in range(32):
        a,b=p.cyclic(6),p.cyclic(3)
        f=tuple((i%3)*j%3 for j in range(6))
        # Independently random variable labels; table is relabeled, map correctly transported.
        aa=rng.sample(range(6),6);bb=rng.sample(range(3),3);inv={q:j for j,q in enumerate(aa)}
        a,b=p.relabel(a,aa),p.relabel(b,bb);f=tuple(bb[f[inv[j]]] for j in range(6))
        hom.append((a,b,f))
        g=list(f);k=rng.randrange(6);g[k]=(g[k]+1)%3;hom.append((a,b,tuple(g)))
    family_list=[r[3] for r in p.topology(rng)["train"] if r[1][0]=="topology_yes"]
    for i in range(32):
        src=rng.choice(family_list);perm=rng.sample(range(4),4);dst=transport(src,perm)
        top.append((src,dst,tuple(perm)))
        for _ in range(100):
            f=tuple(rng.randrange(4) for j in range(4))
            if not continuity_verify(src,dst,f,("continuous",)):break
        else:
            # Choose nontrivial source/target open families for a negative control.
            src=(0,15);dst=tuple(range(16));f=(0,1,2,3)
        top.append((src,dst,f))
    return hom,top
def run(learn):
    hom,top=cases()
    a=[hom_certificate(*r,learn) for r in hom];b=[continuous_certificate(*r,learn) for r in top]
    return {"homomorphism":{"cases":len(hom),"verified":sum(hom_verify(*r,q) for r,q in zip(hom,a)),"positive":sum(q[0]=="homomorphism" for q in a)},"continuity":{"cases":len(top),"verified":sum(continuity_verify(*r,q) for r,q in zip(top,b)),"positive":sum(q[0]=="continuous" for q in b)}}
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--receipt",type=Path,required=True);a.add_argument("--out",type=Path,required=True);v=a.parse_args()
    torch.set_num_threads(1);out={"scope":"Finite group maps and finite topology maps, model-composed local comparisons/Boolean membership, independent exact witnesses. Same learned primitive cells as earlier proof composition; no new local training, not general homological algebra or topology.","seeds":{}}
    for seed,arms in json.loads(v.receipt.read_text())["seeds"].items():
        out["seeds"][seed]={}
        for mode,r in arms.items():
            m=c.Model(mode)
            with np.load(r["checkpoint"]) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            out["seeds"][seed][mode]=run(c.Learned(c.inferred(m)))
    v.out.write_text(json.dumps(out,indent=2)+"\n")
