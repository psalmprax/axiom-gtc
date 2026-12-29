import json,itertools,time
from collections import Counter
from random import Random
import numpy as np
from axiom_gtc.r42_packed_bank import *
from axiom_gtc.r41_series_transcript import quotient_encode_inplace,quotient_rational
from axiom_gtc.r41_series_gates import fixed_generic_counts,scaled_counts

def synd(f,n,js,es):
    a=[0]*n
    for j,e in zip(js,es):
        for k in range(n):a[k]^=f.mul(e,f.power(f.primitive,(k+1)*j))
    return a

def vector_eval(a,t,f):
    if not t:return {}
    xs=np.array(f.anti[:f.order]);anti=np.array(f.anti);log=np.array(f.logs)
    def mulv(a,b):
        aa=np.asarray(a,dtype=np.int64);bb=np.asarray(b,dtype=np.int64)
        return np.where((aa!=0)&(bb!=0),anti[np.maximum(log[aa],0)+np.maximum(log[bb],0)],0)
    p=np.zeros_like(xs);q=np.ones_like(xs);der=np.zeros_like(xs)
    for i in range(t-1,-1,-1):
        p=mulv(p,xs)^a[i];der=mulv(der,xs)^q;q=mulv(q,xs)^a[t+i]
    out={}
    for j in np.flatnonzero(q==0):
        den=f.mul(int(xs[j]),int(der[j]));assert den
        out[int(j)]=f.mul(int(p[j]),f.inv(den))
    return out

f=Field(3);n=4;masks=list(range(1,8));g=tuple(dynamic_small_oracle(3,masks,True));cases=Counter()
separate={}
for w in range(3):
    for js in itertools.combinations(range(7),w):
        for es in itertools.product(range(1,8),repeat=w):
            sy=synd(f,n,js,es);tr=sy.copy();quotient_encode_inplace(tr,f);degrees=tuple(d for _,d,_,_ in quotient_blocks(tr))
            packed,t=encode(tr.copy(),f);assert t==w and decode(packed.copy(),t,f)==tr
            assert vector_eval(packed,t,f)==dict(zip(js,es))
            x=sum(v<<(3*i) for i,v in enumerate(sy));y,phase=simulate_signed(x,g)
            assert y==x and phase==sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2
            cases[str(degrees)]+=1
for deg in ((1,),(2,),(1,1)):
    assert Counter(packed_counts(n,3,deg))==Counter(o for o,q in packed_gates(n,3,deg))
for t in (1,2):
    for inc in (False,True):assert +Counter(scan_counts(n,3,t,masks,inc))==Counter(o for o,q in scan_gates(n,3,t,masks,inc))

f=Field(12);rng=Random(4212);rows=[];forced=0
for k in range(64):
    w=(0,1,2,5,10,20,30,35)[k%8]
    js=rng.sample(range(4095),w);es=[rng.randrange(1,4096) for _ in js]
    # Force leading-zero syndromes on half of multi-error trials.
    if w>=2 and k%2==0:
        s=0
        for j,e in zip(js[:-1],es[:-1]):s^=f.mul(e,f.power(f.primitive,j))
        if s:es[-1]=f.mul(s,f.inv(f.power(f.primitive,js[-1])));forced+=1
    sy=synd(f,70,js,es);tr=sy.copy();quotient_encode_inplace(tr,f)
    b,t=encode(tr.copy(),f);assert t==w and decode(b.copy(),t,f)==tr
    assert vector_eval(b,t,f)==dict(zip(js,es))
    # Independent reference polynomial projective normalization.
    p,q=quotient_rational(tr,f);c=f.inv(q[-1])
    assert [f.mul(c,x) for x in p]+[0]*max(0,t-len(p))==b[:t] if t else p==[0]
    assert [f.mul(c,x) for x in q[:-1]]==b[t:2*t]
    rows.append(dict(weight=w,leading_zero=not sy[0] and w>0,degrees=[d for _,d,_,_ in quotient_blocks(tr)]))
masks=[rng.randrange(1,4096) for _ in range(4095)]
degrees=(1,)*35;p=packed_counts(70,12,degrees)
tr=fixed_generic_counts(70,12)['compute_uncompute_gates']
result={}
for inc in (False,True):
    t0=time.monotonic();scan=scan_counts(70,12,35,masks,inc);c=Counter(tr);c.update({o:2*v for o,v in p.items()});c.update(scan)
    result['incremental' if inc else 'direct']=dict(scan=scan,total=dict(c),count_seconds=time.monotonic()-t0)
r=dict(small_dynamic=dict(cases=dict(cases),total=sum(cases.values()),gates=dict(Counter(o for o,q in g)),width=max(i for o,q in g for i in q)+1),full_word_panel=dict(total=len(rows),forced_leading_zero=forced,rows=rows),full_fixed_generic=dict(width=oracle_width(70,12),transcript_compute_uncompute=tr,packed_compute=p,scan_variants=result,scope='fixed generic full-weight schedule; counted coherent gates, no full KMB emission; nonzero masks'))
print(json.dumps(r['full_fixed_generic'],indent=2));print('small dynamic',r['small_dynamic'],'full',len(rows),'forced',forced)
open('benchmarks/r42/receipt.json','w').write(json.dumps(r,indent=2)+'\n')
