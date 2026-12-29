"""Exhaustive small coherent runtime-mask oracle and actual GF4096 root blocks."""
from collections import Counter
import itertools,random,json,sys
from pathlib import Path
from axiom_gtc.r43_bidirectional_bank import transcript,packed,pad,layout
from axiom_gtc.r45_projective import Emitter,simulate_lanes
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r39plus_runtime_root import lift,scan
from benchmark_r39plus_lowweight import ANTI,m
def small(n,seed):
    rng=random.Random(seed);d=3;f=Field(d);inputs=[];masks=[];expected=0
    for w in range(n//2+1):
        for js in itertools.combinations(range(f.order),w):
            for es in itertools.product(range(1,8),repeat=w):
                sy=[0]*n
                for j,e in zip(js,es):
                    for i in range(n):sy[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
                inputs.append(sum(v<<(i*d) for i,v in enumerate(sy)))
                mask=[rng.randrange(8) for j in range(7)];masks.append(mask)
                expected|=(sum((e&mask[j]).bit_count() for j,e in zip(js,es))%2)<<(len(inputs)-1)
    assert len(set(inputs))==len(inputs)
    cb={j*d+i:sum(((mask[j]>>i)&1)<<l for l,mask in enumerate(masks)) for j in range(f.order) for i in range(d)}
    F=tuple(transcript(n,d))+tuple(packed(n,d))+tuple(pad(n,d));b=Emitter();b.cbit=f.order*d
    G=tuple(lift(F))+tuple(scan(n,d,b))+tuple(lift(F[::-1]))
    out,p,c=simulate_lanes(inputs,layout(n,d)[-1],G,seed=seed+1,initial_classical=cb)
    assert out==inputs and p==expected
    return dict(n=n,d=d,lanes=len(inputs),width=layout(n,d)[-1],gate_counts=c,errors=0,distinct_runtime_mask_seed=seed)
def factor(P,x):
    r=[0]*(len(P)+1)
    for i,c in enumerate(P):r[i]^=m(c,x);r[i+1]^=c
    return r
def bank(e,t):
    # Independent direct residues. Pad exactly the existing R43 monic bank:
    # P,Q multiplied by x^(t-w), irrelevant x=0 excluded from phase scan.
    w=len(e);Q=[1];P=[0]*w
    for j in e:Q=factor(Q,ANTI[j])
    for j,a in e.items():
        R=[1]
        for k in e:
            if k!=j:R=factor(R,ANTI[k])
        for i,v in enumerate(R):P[i]^=m(m(a,ANTI[j]),v)
    return sum(v<<(12*i) for i,v in enumerate([0]*(t-w)+P+[0]*(t-w)+Q[:-1]))

def large(seed):
    rng=random.Random(seed);d=12;n=70;t=35;width=layout(n,d)[-1];counts=Counter();total=0
    sites=[0,1,7,17,100,1034,2048,4094]
    for j in sites:
        inputs=[];masks=[];expected=0;roots=0
        for lane in range(72):
            w=lane%36
            if lane>=36 and w:
                js=[j]+rng.sample([k for k in range(4095) if k!=j],w-1);roots+=1
            else:
                js=rng.sample([k for k in range(4095) if k!=j],w)
            e={k:rng.randrange(1,4096) for k in js};mask=rng.randrange(4096) if lane%8 else 0
            inputs.append(bank(e,t));masks.append(mask)
            expected|=((e.get(j,0)&mask).bit_count()%2)<<lane
        cb={j*d+i:sum(((mask>>i)&1)<<l for l,mask in enumerate(masks)) for i in range(d)}
        b=Emitter();b.cbit=4095*d
        out,p,c=simulate_lanes(inputs,width,scan(n,d,b,[j],True),seed=seed+j,initial_classical=cb)
        assert out==inputs and p==expected;counts.update(c);total+=len(inputs)
    return dict(n=n,d=d,lanes=total,width=width,site_count=len(sites),root_lanes=35*len(sites),nonroot_lanes=37*len(sites),gate_counts=dict(counts),errors=0,scope="8 actual GF4096 location blocks; independently constructed padded polynomial banks, NOT full synthesis or 4095-location runtime replay")
if __name__=='__main__':
    r={'scope':'research-only coherent runtime-mask signed root phase; HMR repaid exactly, no KMB export','small':[small(n,39004550+n) for n in (4,6)],'large':large(39004564)}
    Path(sys.argv[1]).write_text(json.dumps(r,indent=2)+'\n');print(r)
