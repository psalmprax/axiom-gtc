"""Matched old/new prepared chain execution, including SciPy block reference."""
from csr_chain_batch_ab import *


def run(old_path,new_path):
    libs={name:(plan_bind(path),batch_bind(path)) for name,path in [('old',old_path),('new',new_path)]}
    cases=[(str(n),p,[n]*(depth+1)) for n,p,depth in CASES]+[('rectangular',3,[32,128,64,256,16]),('wide',0.001,[10000]*3),('dense-row',20,[128]*4),('holdout-wide',0.02,[4096]*4),('holdout-rect',12,[96,256,32,128])]
    records=[]
    for case,p,dims in cases:
        mats,vector=fixture(dims,p,72831+sum(dims));data,args=descriptors(dims,mats)
        work=args[-1]; handles={};payloads={}; prep={}
        for name,((_,create,execute,free),batch) in libs.items():
            timings=[]
            for _ in range(7):
                h=H();payload=SZ();t=time.perf_counter_ns();assert create(*args,C.byref(h),C.byref(payload))==0
                timings.append(time.perf_counter_ns()-t);free(h)
            h=H();payload=SZ();assert create(*args,C.byref(h),C.byref(payload))==0
            handles[name]=h;payloads[name]=payload.value;prep[name]=timings
        sm=[csr_matrix((np.array(v,dtype=np.int64),np.array(ci,dtype=np.int32),np.array(rp,dtype=np.int32)),shape=(m,n)) for m,n,(rp,ci,v,_) in zip(dims,dims[1:],data)]
        try:
            for lanes in (1,4,16):
                rng=random.Random(43789+sum(dims)+lanes)
                vs=[vector]+[[rng.choice((-2,-1,0,1,2)) for _ in range(dims[-1])] for _ in range(lanes-1)]
                bound=max(abs(x) for v in vs for x in v)
                for a in reversed(mats):
                    counts={}
                    for (i,j),v in a:counts[i]=counts.get(i,0)+1
                    bound*=max(counts.values(),default=0)*max((abs(v) for _,v in a),default=0)
                    assert bound<2**63
                expected=[oracle(dims,mats,v) for v in vs]
                x=np.ascontiguousarray(np.array(vs,dtype=np.int64).T); xx=(I64*x.size)(*x.ravel());out=(I64*(dims[0]*lanes))()
                def make(name):
                    (_,_,execute,_),batch=libs[name];h=handles[name]
                    def run():
                        status=execute(h,xx,len(xx),work,out,len(out)) if lanes==1 else batch(h,xx,lanes,len(xx),work*lanes,out,len(out))
                        assert status==0
                        return out
                    return run
                def scipy_block():
                    y=x[:,0] if lanes==1 else x
                    for a in reversed(sm):y=a@y
                    return y
                funcs={'old':make('old'),'new':make('new'),'scipy':scipy_block}
                def verify(result):assert np.asarray(result).reshape(dims[0],lanes).T.tolist()==expected,(case,lanes)
                for fn in funcs.values():verify(fn())
                loops=100 if max(dims)<=256 else 30
                times={name:[] for name in funcs};digest=hashlib.sha256(repr(expected).encode()).hexdigest()
                for rep in range(7):
                    for name in (list(funcs) if rep%2==0 else list(reversed(funcs))):
                        fn=funcs[name];t=time.perf_counter_ns()
                        for _ in range(loops):result=fn()
                        elapsed=(time.perf_counter_ns()-t)/loops;verify(result);times[name].append(elapsed)
                        records.append(dict(case=case,density=p,depth=len(dims)-1,vectors=lanes,method=name,repeat=rep,loops=loops,ns_per_batch=elapsed,digest=digest))
                print(case,p,lanes,[(name,round(statistics.median(v)/1000,3)) for name,v in times.items()],flush=True)
            for name,times in prep.items():
                for rep,elapsed in enumerate(times):records.append(dict(case=case,density=p,depth=len(dims)-1,vectors=0,method=name+'_prepare',repeat=rep,loops=1,ns_per_batch=elapsed,digest=''))
        finally:
            for name,h in handles.items():libs[name][0][3](h)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old');p.add_argument('new');p.add_argument('--output',default='csr-chain-compact-ab.csv');args=p.parse_args()
    records=run(args.old,args.new)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
