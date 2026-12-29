"""Enumerate the complete small-field full-weight panel, with explicit refusal."""
import json,itertools
from random import Random
from collections import Counter
from axiom_gtc.r41_generic_oracle import *
from axiom_gtc.r41_series_transcript import Field,quotient_encode_inplace,quotient_blocks
from axiom_gtc.r41_inplace_field import inverse_gates,inverse_scratch
from axiom_gtc.r41_qd import QD_counts
f=Field(3);n=4;masks=[Random(41+j).randrange(8) for j in range(7)]
g=tuple(full_oracle(n,3,masks));result=Counter()
for js in itertools.combinations(range(7),2):
    for es in itertools.product(range(1,8),repeat=2):
        sy=[0]*n
        for j,e in zip(js,es):
            for k in range(n):sy[k]^=f.mul(e,f.power(f.primitive,(k+1)*j))
        q=sy.copy();quotient_encode_inplace(q,f);blocks=quotient_blocks(q)
        if len(blocks)!=2 or not all(d==1 and complete for _,d,_,complete in blocks):
            result['outside_promise']+=1;continue
        x=sum(v<<(3*i) for i,v in enumerate(sy));y,phase=simulate_signed(x,g)
        assert y==x and phase==sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2
        result['signed_oracle_passed']+=1
assert sum(result.values())==1029
assert oracle_counts(n,3,masks)['total_CCX_exact']==sum(o=='CCX' for o,q in g)
r=dict(small_panel=dict(result),small_gates=dict(Counter(o for o,q in g)),full_count=oracle_counts(70,12,[0]*4095),inverse_gf12=dict(width=12+inverse_scratch(12),gates=dict(Counter(o for o,q in inverse_gates(12)))),qd=QD_counts(70,12))
print(json.dumps(r,indent=2));open('benchmarks/r41/oracle_receipt.json','w').write(json.dumps(r,indent=2)+'\n')
# Separate QD candidate: fresh full-weight panel, explicit pivot refusal.
import numpy as np
from axiom_gtc.r41_qd import execute,evaluate_many_transcript
f=Field(12);rng=Random(4109);xs=[f.power(f.primitive,j) for j in range(f.order)];out=[]
for k in range(32):
    js=rng.sample(range(4095),35);es=[rng.randrange(1,4096) for _ in js];sy=[0]*70
    for j,e in zip(js,es):
        for i in range(70):sy[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
    try:
        t=execute(sy,f);assert execute(t,f,True)==sy
    except ValueError:
        out.append('zero_pivot');continue
    p,q,w=evaluate_many_transcript(t,xs,f)
    recovered={i:f.mul(f.mul(int(p[i]),int(p[i])),f.inv(f.mul(xs[i],int(w[i])))) for i in np.flatnonzero(q==0)}
    out.append('exact' if recovered==dict(zip(js,es)) else 'mismatch')
r['qd_full_weight_panel']=dict(Counter(out))
assert 'mismatch' not in out
open('benchmarks/r41/oracle_receipt.json','w').write(json.dumps(r,indent=2)+'\n')
print(r['qd_full_weight_panel'])
