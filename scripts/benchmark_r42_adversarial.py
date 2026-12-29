"""Plant exact rational functions P=x^k/Q, forcing a long leading gap."""
import json
from random import Random
from axiom_gtc.r41_series_transcript import Field,quotient_encode_inplace,scaled_reciprocal_inplace,quotient_blocks
from axiom_gtc.r42_packed_bank import value_at,encode,decode,run_plan,block_plan
f=Field(12);rng=Random(4242)
def Bflags(a,limit):
    B=[1]
    for r in range(1,limit+1):
        B.append(sum(B[i] and not any(a[2*i:i+r-1]) and bool(a[i+r-1]) for i in range(r))%2)
    return B
rows=[]
for w in (2,5,10,20,35):
    for gap in sorted({1,2,w//2,w-1,w}):
        if not 1<=gap<=w:continue
        js=rng.sample(range(4095),w);xs=[f.anti[j] for j in js];k=w-gap
        es=[]
        for i,x in enumerate(xs):
            der=1
            for j,y in enumerate(xs):
                if i!=j:der=f.mul(der,x^y)
            es.append(f.mul(f.power(x,k),f.inv(f.mul(x,der))))
        sy=[0]*70
        for x,e in zip(xs,es):
            for i in range(70):sy[i]^=f.mul(e,f.power(x,i+1))
        assert not any(sy[:gap-1]) and sy[gap-1]==1
        a=sy.copy()
        for j in range(70):
            B=Bflags(a,j//2);sel=sum(B[i] and not any(a[2*i:j]) and bool(a[j]) for i in range(j//2+1) if 2*(j-i+1)<=70)%2
            if sel:scaled_reciprocal_inplace(a,j,f)
        tr=sy.copy();quotient_encode_inplace(tr,f);assert a==tr
        t=max(i for i,v in enumerate(Bflags(a,35)) if v);assert t==w
        assert quotient_blocks(tr)[0][1]==gap
        for m in range(68,-1,-2):
            if not (Bflags(a,m//2)[-1] and t>m//2):continue
            dd=next(i-m+1 for i in range(m,70) if a[i]);kk=t-m//2-dd
            run_plan(a,f,block_plan(m,kk,dd))
            assert t-m//2-next(i for i in range(t-m//2-1,-1,-1) if a[m+i])==dd
        assert a==encode(tr.copy(),f)[0] and decode(a.copy(),t,f)==tr
        recovered={j:e for j,x in enumerate(f.anti[:f.order]) if (e:=value_at(a,t,x,f))}
        assert recovered==dict(zip(js,es))
        assert a[:t]==[int(i==k) for i in range(t)]
        rows.append(dict(weight=w,forced_gap=gap,degree_sequence=[d for _,d,_,_ in quotient_blocks(tr)]))
print(len(rows),'adversarial full GF4096 cases exact, max gap',max(r['forced_gap'] for r in rows))
open('benchmarks/r42/adversarial_receipt.json','w').write(json.dumps(dict(total=len(rows),scope='planted rational functions with leading quotient degrees up to35; full-field word-level dynamic schedule, not full gate emission',rows=rows),indent=2)+'\n')
