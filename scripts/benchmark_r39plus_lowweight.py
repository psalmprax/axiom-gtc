"""Non-score independently planted DQI panel, exact word-level alternatives only."""
import functools,operator,json, random, collections, hashlib,time,sys
from pathlib import Path
import numpy as np
from axiom_gtc.r45_projective import direct_error_values, chart, extract, F
from axiom_gtc.r41_series_transcript import quotient_encode_inplace, quotient_decode_inplace, quotient_evaluate_many, Field, quotient_blocks
SEED=39004543
def mul(a,b):
    v=0
    while b:
        if b&1:v^=a
        a<<=1
        if a&4096:a^=0x1053
        b>>=1
    return v
ANTI=[1]
for _ in range(4094):ANTI.append(mul(ANTI[-1],2))
LOG={v:i for i,v in enumerate(ANTI)}
def m(a,b):return ANTI[(LOG[a]+LOG[b])%4095] if a and b else 0
def inv(a):return ANTI[-LOG[a]%4095] if a else 0
def synd(e):
    return [functools.reduce(operator.xor,(mul(v,ANTI[(k*j)%4095]) for j,v in e.items()),0) for k in range(1,71)]
def bm(s):
    C=[1]+[0]*70;B=C[:];L=0;b=1;delta=1
    for n,z in enumerate(s):
        for i in range(1,L+1):z^=m(C[i],s[n-i])
        if not z:delta+=1;continue
        T=C[:];r=m(z,inv(b))
        for i in range(71-delta):C[i+delta]^=m(r,B[i])
        if 2*L<=n:L=n+1-L;B=T;b=z;delta=1
        else:delta+=1
    return L,C[:L+1]
def forced_gap(w,g,rng):
    js=rng.sample(range(4095),w);xs=[ANTI[j] for j in js];es=[]
    for i,x in enumerate(xs):
        der=1
        for j,y in enumerate(xs):
            if i!=j:der=m(der,x^y)
        es.append(m(ANTI[(LOG[x]*(w-g))%4095],inv(m(x,der))))
    return dict(zip(js,es))
def polynomial_eval(p,x):
    v=0
    for a in reversed(p):v=m(v,x)^a
    return v
def check(e):
    s=synd(e);L,C=bm(s)
    assert L==len(e)
    roots=[j for j,x in enumerate(ANTI) if polynomial_eval(C,inv(x))==0]
    assert set(roots)==set(e)
    z=quotient_encode_inplace(s[:],F);p,q,w=quotient_evaluate_many(z,ANTI,F)
    rr={i:m(m(m(int(p[i]),int(p[i])),inv(int(w[i]))),inv(ANTI[i])) for i in np.flatnonzero(q==0)}
    assert rr==e and quotient_decode_inplace(z[:],F)==s
    blocks=quotient_blocks(z)
    try:out,*_=direct_error_values(s,False);generic='exact' if {LOG[x]:v for x,v in out.items()}==e else 'wrong'
    except (ValueError,AssertionError):generic='refusal'
    try:out,heads,c,flags,N,D=direct_error_values(s,True);tail='exact' if {LOG[x]:v for x,v in out.items()}==e else 'wrong'; flips=tuple(i for i,v in enumerate(flags) if v)
    except (ValueError,AssertionError):tail='refusal';flips=()
    return dict(weight=len(e),degree=L,first_gap=next((i+1 for i,v in enumerate(s) if v),0),laurent_blocks=len(blocks),laurent_degree=sum(b[1] for b in blocks),generic=generic,tail=tail,tail_flip_indices=flips)
def main():
    old=json.load(open(sys.argv[1]));rng=random.Random(SEED);rows=[]
    for r in old['rows']:
        e=dict(zip(r['error_positions'],r['error_values']))
        rows.append(dict(panel='R39-frozen',index=r['index'],r39_value_error=r['value_error'],r39_raw_phase_error=r['raw_phase_error'],**check(e)))
    for w in range(1,36):
        for g in sorted(set((1,w,(w+1)//2))):
            e=forced_gap(w,g,rng);r=check(e);assert r['first_gap']==g
            rows.append(dict(panel='fresh-forced-gap',index=len(rows),**r))
    k=np.arange(36,dtype=float);off=np.sqrt(k[1:]*(4095-k[1:]+1));d=(4096-2*2016)/np.sqrt(2016*(4096-2016));_,vecs=np.linalg.eigh(np.diag(k*d)+np.diag(off,1)+np.diag(off,-1));p=vecs[:,-1]**2
    from collections import Counter
    labels=Counter((r['panel'],r['generic'],r['tail']) for r in rows)
    receipt=dict(seed=SEED,word_rows=len(rows),official_low_weight_probability=float(sum(p[1:18])),official_zero_weight_probability=float(p[0]),official_expected_4096_low_weight=float(4096*sum(p[1:18])),official_expected_102400_low_weight=float(102400*sum(p[1:18])),outcomes={str(k):v for k,v in labels.items()},rows=rows)
    Path(sys.argv[2]).write_text(json.dumps(receipt,indent=2)+'\n');print({k:v for k,v in receipt.items() if k!='rows'})
if __name__=='__main__':main()
