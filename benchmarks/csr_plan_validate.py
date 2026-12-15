from csr_plan_ab import *
import sys
from concurrent.futures import ThreadPoolExecutor
f,create,execute,free=bindings(sys.argv[1])
rng=random.Random(920516)
for i in range(500):
    m,k=rng.randrange(1,9),rng.randrange(1,9);n=rng.choice([1,4,16,63,64,65,129,130,257,100000])
    def mat(r,c):
        keys=sorted(rng.sample(range(r*c),min(r*c,rng.randrange(40))));return [(divmod(x,c),rng.choice([-7,-1,1,7])) for x in keys]
    a,b=mat(m,k),mat(k,n);ca,cb=csr(m,a),csr(k,b);h=H();s=SZ();p=SZ();cap=min(m*n,100000)
    prepare=(m,k,n,ca[0],ca[1],ca[3],cb[0],cb[1],cb[3])
    assert create(*prepare,1000000,cap,C.byref(h),C.byref(s),C.byref(p))==0
    try:
        for variant in range(3):
            if variant:
                a=[(ix,rng.choice([-11,-1,1,11])) for ix,_ in a];b=[(ix,rng.choice([-11,-1,1,11])) for ix,_ in b]
                ca,cb=csr(m,a),csr(k,b)
            expected=oracle(a,b)
            def run(work=1000000,cap=s.value,capacity=s.value,an=ca[3]):
                rr=(U32*(m+1))(*([99]*(m+1)));rc=(U32*capacity)(*([99]*capacity));rv=(I64*capacity)(*([99]*capacity));cnt=SZ(99)
                status=execute(h,ca[2],an,cb[2],cb[3],work,cap,rr,rc,rv,capacity,C.byref(cnt))
                if status==0:
                    assert cnt.value==len(expected);assert [((i,rc[j]),rv[j]) for i in range(m) for j in range(rr[i],rr[i+1])]==expected
                else: assert cnt.value==99 and all(v==99 for v in rr) and all(v==99 for v in rc) and all(v==99 for v in rv)
                return status
            assert run()==0
            if p.value:assert run(work=p.value-1)==1
            if s.value:
                assert run(cap=s.value-1,capacity=s.value-1)==1
                assert run(capacity=s.value-1)==4
            assert run(an=ca[3]+1)==1
        if i%50==0:
            with ThreadPoolExecutor(max_workers=8) as pool: assert list(pool.map(lambda _:run(),range(32)))==[0]*32
    finally:free(h)
    if p.value:
        h=H(99);sn=SZ(99);pn=SZ(99)
        assert create(*prepare,p.value-1,cap,C.byref(h),C.byref(sn),C.byref(pn))==1
        assert (h.value,sn.value,pn.value)==(99,99,99)
# malformed pattern, zero coefficient and overflow, zero-product and byte boundaries separately in native smoke
print('500 patterns, 1500 changed-value oracle comparisons, limit/size rejection and 320 concurrent executions passed')
