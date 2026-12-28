"""Exact torus-normal-form obstruction to product/trig feature-span equivalence."""
from collections import Counter,defaultdict
from pathlib import Path
from math import comb,isqrt
import argparse,json
from axiom_gtc.coherent_amplitude_phase_r33 import pauli_poly,all_low_weight_observables
from benchmark_r33_coherent_residual import dictionary,GRAPHS

def reduce_torus(poly):
    # sin(a)^2 = 1-cos(a)^2. Canonical normal form has sin powers <=1.
    out=defaultdict(int)
    for mon,c in poly.items():
        cnt=Counter(mon);row={():c}
        for i in range(16):
            s=cnt[2*i];z=cnt[2*i+1];m=s//2;terms=[((2*i,)*(s%2)+(2*i+1,)*(z+2*j),(-1)**j*comb(m,j)) for j in range(m+1)]
            nxt=defaultdict(int)
            for x,v in row.items():
                for y,e in terms:nxt[x+y]+=v*e
            row={k:v for k,v in nxt.items() if v}
        for k,v in row.items():out[k]+=v
    return {k:v for k,v in out.items() if v}

def modular_rank(rows,prime=65521):
    assert prime>2 and all(prime%i for i in range(2,isqrt(prime)+1))
    pivot={};witness=[]
    for i,r in enumerate(rows):
        v={k:c%prime for k,c in r.items() if c%prime}
        while v:
            k=min(v)
            if k not in pivot:
                inv=pow(v[k],-1,prime);pivot[k]={j:c*inv%prime for j,c in v.items()};witness.append((i,k));break
            c=v[k]
            for j,s in pivot[k].items():
                a=(v.get(j,0)-c*s)%prime
                if a:v[j]=a
                else:v.pop(j,None)
    return len(pivot),witness

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    obs,_,ce=dictionary()
    control=[reduce_torus(pauli_poly(o,mode='product')) for o in obs]+[reduce_torus({v:1}) for v in ce]
    support=set().union(*(set(p) for p in control));rows=[]
    for edges in GRAPHS:
        ent=[reduce_torus(pauli_poly(o,edges)) for o in obs]
        projected=[{k:v for k,v in p.items() if k not in support} for p in ent]
        rank,w=modular_rank(projected);individual=[j for j,p in enumerate(projected) if p]
        witness=next((dict(observable=obs[j],monomial=min(projected[j]),coefficient=projected[j][min(projected[j])]) for j in individual),None)
        rows.append(dict(edges=edges,quantum_dictionary=len(obs),product_and_classical_controls=len(control),control_support=len(support),individual_outside_control_span=len(individual),independent_new_directions_lower_bound=rank,prime=65521,witness=witness,pivot_receipt=w))
        print(edges,len(individual),rank,witness,flush=True)
    a.out.write_text(json.dumps({'scope':'exact formal functions of 16 independently variable angles on the product of circles; rank over a prime is a lower bound over rationals; no trained-model or hardware advantage implication','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
