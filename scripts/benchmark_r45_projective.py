"""Actual signed primitive stage replay, not a complete phase oracle."""
import json,time,argparse
from pathlib import Path
from random import Random
from axiom_gtc.r45_projective import *

def synd(err,m):
    S=[0]*(2*m)
    for x,e in err.items():
        for i in range(2*m):S[i]^=F.mul(e,F.power(x,i+1))
    return S

def main():
    arg=argparse.ArgumentParser();arg.add_argument("--fast",action="store_true");args=arg.parse_args();fast=args.fast
    rng=Random(4545);m=35;cases=[];expected=[];rows=[];refused=0;attempts=0
    # Fresh full-size generic domain, independently recover all locations/
    # magnitudes using polynomial residues, not emitter output.
    while len(cases)<64:
        attempts+=1;err={F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),m)};S=synd(err,m)
        try:out,heads,c,flags,N,D=direct_error_values(S,False)
        except (ValueError,AssertionError):refused+=1;continue
        assert out==err
        x=sum(v<<(12*i) for i,v in enumerate(S));cases.append(x);expected.append(sum(v<<(24*i) for i,v in enumerate(heads))|(c<<(24*m)))
        rows.append(dict(weight=m,locations=list(err),values=list(err.values())))
    # Lower-weight test is diagnostic: use zero-pivot swaps in word-level
    # reference, explicitly keep every refusal/nonmatching case.
    outcome=Counter()
    for w in (0,1,2,5,10,20,30,31,32,33,34,35):
        for j in range(8):
            err={F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),w)};S=synd(err,m)
            try:out,*_=direct_error_values(S,True)
            except (ValueError,AssertionError):outcome[f'{w}_refused']+=1;continue
            outcome[f'{w}_exact' if out==err else f'{w}_mismatch']+=1
    print('word panels',attempts,refused,dict(outcome),flush=True)
    b=Emitter();now=time.monotonic();y,p,co=simulate_lanes(cases,24*m+48+int(fast),extract_gates(m,b,fast=fast),seed=4546)
    assert y==expected and p==0;print('forward',co,'elapsed',time.monotonic()-now,flush=True)
    z,bp,rev=simulate_lanes(y,24*m+48+int(fast),extract_gates(m,b,True,fast=fast),seed=4547)
    assert z==cases and bp==0;print('reverse',rev,'elapsed',time.monotonic()-now,flush=True)
    total=Counter(co);total.update(rev)
    r=dict(scope='actual generic full-weight 35-node projective extraction and exact measured inverse stage; no synthesis/complete phase decoder',width=24*m+48+int(fast),attempts=attempts,refused=refused,full_weight_cases=len(cases),total_CCX=total['CCX'],forward=co,reverse=rev,phase_errors=0,restoration_errors=0,low_weight_word_diagnostics=dict(outcome),rows=rows,elapsed=time.monotonic()-now)
    Path('benchmarks/r45/projective_fast_receipt.json' if fast else 'benchmarks/r45/projective_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
    print({k:v for k,v in r.items() if k!='rows'})
if __name__=='__main__':main()
