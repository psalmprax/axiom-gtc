"""Compare two ABI-10 symbolic plan implementations (native timing)."""
from csr_plan_ab import *
import sys
names=['old','prep3']
if len(sys.argv)!=3: raise SystemExit('usage: csr_plan_preparation_ab.py OLD.so NEW.so')
libs={name:bindings(path) for name,path in zip(names,sys.argv[1:])}
records=[]
for n,p in CASES:
    a,b=fixture(n,p);expected=oracle(a,b);ca,cb=csr(n,a),csr(n,b);cap=min(n*n,100000)
    rr=(U32*(n+1))();rc=(U32*cap)();rv=(I64*cap)();cnt=SZ(); handles={}; build={name:[] for name in names};times={name:[] for name in names}
    for name,(_,create,execute,free) in libs.items():
        for _ in range(9):
            h=H();sn=SZ();pr=SZ();t=time.perf_counter_ns();assert create(n,n,n,ca[0],ca[1],ca[3],cb[0],cb[1],cb[3],1000000,cap,C.byref(h),C.byref(sn),C.byref(pr))==0;build[name].append(time.perf_counter_ns()-t);free(h)
        h=H();assert create(n,n,n,ca[0],ca[1],ca[3],cb[0],cb[1],cb[3],1000000,cap,C.byref(h),C.byref(sn),C.byref(pr))==0;handles[name]=h
    loops=100 if n<512 else 20
    def verify():assert cnt.value==len(expected) and [((i,rc[j]),rv[j]) for i in range(n) for j in range(rr[i],rr[i+1])]==expected
    try:
        for name in names:
            assert libs[name][2](handles[name],ca[2],ca[3],cb[2],cb[3],10000000,cap,rr,rc,rv,cap,C.byref(cnt))==0;verify()
        for repeat in range(9):
            for name in (names if repeat%2==0 else names[::-1]):
                f=libs[name][2];args=(handles[name],ca[2],ca[3],cb[2],cb[3],10000000,cap,rr,rc,rv,cap,C.byref(cnt));t=time.perf_counter_ns()
                for _ in range(loops):assert f(*args)==0
                elapsed=(time.perf_counter_ns()-t)/loops;verify();times[name].append(elapsed)
                records.append(dict(n=n,p=p,method=name,phase='execute',repeat=repeat,loops=loops,ns_per_call=elapsed,digest=hashlib.sha256(repr(expected).encode()).hexdigest()))
        for name in names:
            for repeat,v in enumerate(build[name]): records.append(dict(n=n,p=p,method=name,phase='prepare',repeat=repeat,loops=1,ns_per_call=v,digest=hashlib.sha256(repr(expected).encode()).hexdigest()))
        print(n,p,[(name,round(statistics.median(times[name])/1000,3),round(statistics.median(build[name])/1000,3)) for name in names],flush=True)
    finally:
        for name,h in handles.items():libs[name][3](h)
Path('csr-plan-preparation-ab.json').write_text(json.dumps(records,indent=2))
