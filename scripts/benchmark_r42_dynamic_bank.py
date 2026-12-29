import json,itertools,time
from collections import Counter
from random import Random
from axiom_gtc.r42_dynamic_bank import *
from axiom_gtc.r42_clean_inverse import clean_inverse_gates,compact_counts
from axiom_gtc.r41_series_gates import simulate_basis
from axiom_gtc.r41_series_transcript import Field,quotient_encode_inplace,scaled_reciprocal_inplace,quotient_blocks
from axiom_gtc.r42_packed_bank import encode,decode,run_plan,block_plan,scan_counts

f=Field(3);rows=[]
for n in (4,6,8):
    masks=list(range(1,8));g=tuple(oracle(n,3,masks));width=layout(n,3)[-1];inputs=[];phases=bytearray();truth=[]
    t0=time.monotonic()
    for w in range(n//2+1):
        for js in itertools.combinations(range(7),w):
            for es in itertools.product(range(1,8),repeat=w):
                a=[0]*n
                for j,e in zip(js,es):
                    for i in range(n):a[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
                inputs.append(sum(v<<(3*i) for i,v in enumerate(a)));truth.append(sum((e&masks[j]).bit_count() for j,e in zip(js,es))&1)
    target=0
    for i,b in enumerate(truth):
        if b:target|=1<<i
    assert len(set(inputs))==len(inputs)
    same,phase=simulate_bitsliced(inputs,g,width);assert same and phase==target
    c=dynamic_counts(n,3,masks)
    assert c['total_CCX']==Counter(o for o,q in g)['CCX']
    fg=tuple(fast_oracle(n,3,masks));same2,phase2=simulate_bitsliced(inputs,fg,width);assert same2 and phase2==target
    fc=fast_counts(n,3,masks);assert fc['total_CCX']==Counter(o for o,q in fg)['CCX']
    rows.append(dict(words=n,valid_inputs=len(inputs),width=width,gates=dict(Counter(o for o,q in g)),fast_gates=dict(Counter(o for o,q in fg)),count_exact=True,all_restored=same,phase_mismatches=(phase^target).bit_count(),fast_all_restored=same2,fast_phase_mismatches=(phase2^target).bit_count(),elapsed=time.monotonic()-t0))
    print(rows[-1],flush=True)

# Full parameter word-level scheduling: independently implement B recurrence
# and degree erase test, comparing to R41 and R42 reference functions.
f=Field(12);rng=Random(4239);full=[]
def Bflags(a,limit):
    B=[1]
    for r in range(1,limit+1):
        B.append(sum(B[i] and not any(a[2*i:i+r-1]) and bool(a[i+r-1]) for i in range(r))%2)
    return B
for z in range(64):
    w=(0,1,2,5,10,20,30,35)[z%8];js=rng.sample(range(4095),w);es=[rng.randrange(1,4096) for _ in js]
    if w>=2 and z%3==0:
        u=0
        for j,e in zip(js[:-1],es[:-1]):u^=f.mul(e,f.anti[j])
        if u:es[-1]=f.mul(u,f.inv(f.anti[js[-1]]))
    sy=[0]*70
    for j,e in zip(js,es):
        for i in range(70):sy[i]^=f.mul(e,f.power(f.anti[j],i+1))
    a=sy.copy()
    for j in range(70):
        B=Bflags(a,j//2)
        sel=sum(B[i] and not any(a[2*i:j]) and bool(a[j]) for i in range(j//2+1) if 2*(j-i+1)<=70)%2
        if sel:scaled_reciprocal_inplace(a,j,f)
    b=sy.copy();quotient_encode_inplace(b,f);assert a==b
    t=max(i for i,v in enumerate(Bflags(a,35)) if v);assert t==w
    for m in range(68,-1,-2):
        active=Bflags(a,m//2)[-1] and t>m//2
        if not active:continue
        dd=next(i-m+1 for i in range(m,70) if a[i]);k=t-m//2-dd
        run_plan(a,f,block_plan(m,k,dd));after=next(i for i in range(t-m//2-1,-1,-1) if a[m+i])
        assert t-m//2-after==dd
    assert a==encode(b.copy(),f)[0];assert decode(a.copy(),t,f)==b
    full.append(dict(weight=w,leading_zero=not sy[0] and w>0,degrees=[dd for _,dd,_,_ in quotient_blocks(b)]))
print('full schedule',len(full),flush=True)

g=clean_inverse_gates(12)
for x in range(4096):
    y=simulate_basis(x,g);assert y==x|(f.inv(x)<<12);assert simulate_basis(y,g[::-1])==x
print('clean inverse all 4096',flush=True)
masks=[rng.randrange(1,4096) for _ in range(4095)]
compact=compact_counts(70,12,(1,)*35)
fixed=Counter();fixed.update({k:2*v for k,v in compact['packed'].items()});fixed.update({k:2*v for k,v in compact['transcript'].items()});fixed.update(scan_counts(70,12,35,masks,True))
print('compact fixed',compact['width'],fixed,flush=True)
dyn=dynamic_counts(70,12,masks)
r=dict(small=rows,full_word_schedules=dict(total=len(full),rows=full),clean_inverse=dict(width=36,all_4096=True,gates=dict(Counter(o for o,q in g))),compact_generic=dict(width=max(compact['width'],70*12+30+2),gates=dict(fixed)),full_dynamic_derived_count=dyn,full_fast_dynamic_derived_count=fast_counts(70,12,masks),scope='fixed classical masks; all correctable weights via coherent dynamic schedule; full 887 layout and static gate count are derived, not full emitted competition KMB')
print('full dynamic',dyn,flush=True)
open('benchmarks/r42/dynamic_receipt.json','w').write(json.dumps(r,indent=2)+'\n')
