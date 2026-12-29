import json
from random import Random
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r42_syndrome_character import *
from axiom_gtc.r42_packed_bank import scan_counts
rng=Random(4232);f=Field(12);fw,_=dual_tables(12);n=70
rows=[]
for mode in ('structured','structured_plus_16','structured_plus_100','sparse16','random'):
    coeff=[rng.randrange(4096) for _ in range(n)]
    m=[fw[f.mul(x,eval_poly(coeff,x,f))] for x in f.anti[:f.order]]
    if mode.startswith('structured_plus'):
        for j in rng.sample(range(f.order),int(mode.rsplit('_',1)[1])):m[j]^=rng.randrange(1,4096)
    if mode=='sparse16':
        m=[0]*f.order
        for j in rng.sample(range(f.order),16):m[j]=rng.randrange(1,4096)
    if mode=='random':m=[rng.randrange(4096) for _ in range(f.order)]
    c,r=propose(m,n,12,panels=8);assert validate_decomposition(m,c,r,12)
    if mode=='structured':assert c==coeff and not any(r)
    for k in range(12):
        js=rng.sample(range(4095),k*3+1);es=[rng.randrange(1,4096) for _ in js];sy=[0]*n
        for j,e in zip(js,es):
            x=f.anti[j]
            for i in range(n):sy[i]^=f.mul(e,f.power(x,i+1))
        assert linear_phase(sy,c,12)^ (sum((e&r[j]).bit_count() for j,e in zip(js,es))&1)==sum((e&m[j]).bit_count() for j,e in zip(js,es))&1
    count=sum(bool(x) for x in r);original=sum(bool(x) for x in m)
    row=dict(mode=mode,original_nonzero=original,residual_nonzero=count,linear_Z=sum(1 for _ in linear_gates(c,12)),root_CCX_before=original*198,root_CCX_after=count*198,full_decoder_bypassed=count==0)
    rows.append(row);print(row,flush=True)
open('benchmarks/r42/character_receipt.json','w').write(json.dumps(dict(scope='exact fixed-mask syndrome character decomposition; synthetic masks; arbitrary/random official mask not presumed structured',rows=rows,planted_phase_checks=60),indent=2)+'\n')
