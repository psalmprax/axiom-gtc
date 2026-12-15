"""Matched projected-plan A/B, same packed endpoint layouts and oracle."""
from csr_chain_projected_ab import *

CASES_PRUNE=[("wide4096",0.02,[4096]*4),("dense-row",20,[128]*4),("deep-medium",0.03,[2048]*5),("medium-deep",0.9,[320]*7),("mixed-dense",20,[128]*4),("mixed-deep",10,[96]*5)]

def run(old,new):
    _,_,_,free=plan_bind(old);create,old_coord,old_execute=projected_bind(old)
    _,_,_,new_free=plan_bind(new)
    create_proj,coord,execute=projected_bind(new)
    records=[]
    for case,p,dims in CASES_PRUNE:
        mats,vector=fixture(dims,p,72831+sum(dims))
        if case.startswith('mixed-'):
            mats[0]=[(ij,v*(1<<25)) for ij,v in mats[0]]
        data,args=descriptors(dims,mats);work=args[-1]
        handles={};prep={}
        try:
            makers=[('old',create,free),('projected',create_proj,new_free)]
            for name,cr,fr in makers: prep[name]=[]
            for repeat in range(7):
                for name,cr,fr in (makers if repeat%2==0 else makers[::-1]):
                    h=H();pay=SZ();t=time.perf_counter_ns();assert cr(*args,C.byref(h),C.byref(pay))==0;prep[name].append(time.perf_counter_ns()-t);fr(h)
            for name,cr,fr in makers:
                h=H();pay=SZ();assert cr(*args,C.byref(h),C.byref(pay))==0;handles[name]=h
            ins,outs=coordinates(coord,handles['projected']);assert (ins,outs)==coordinates(old_coord,handles['old']);assert ins==sorted({j for (_,j),v in mats[-1]})
            active=sorted({i for (i,_),v in mats[0]});assert outs==(active if len(active)<=dims[0]//4 else list(range(dims[0])))

            for lanes in (9,17,24,48,64,96,127):
                if work*lanes>10_000_000: continue
                rng=random.Random(43789+sum(dims)+lanes)
                x=np.zeros((dims[-1],lanes),dtype=np.int64)
                for j in ins:x[j]=[rng.randint(-2,2) for _ in range(lanes)]
                bound=2
                for a in reversed(mats):
                    counts={}
                    for (i,j),v in a:counts[i]=counts.get(i,0)+1
                    bound*=max(counts.values(),default=0)*max((abs(v) for _,v in a),default=0)
                    assert bound<2**63
                expected=np.array([oracle(dims,mats,v) for v in x.T.tolist()],dtype=np.int64).T
                packed=np.ascontiguousarray(x[ins]);px=(I64*packed.size).from_buffer(packed)
                z=(I64*(len(outs)*lanes))()
                def old_run():
                    assert old_execute(handles['old'],px,lanes,len(px),work*lanes,z,len(z))==0
                    return z
                def projected_run():
                    assert execute(handles['projected'],px,lanes,len(px),work*lanes,z,len(z))==0
                    return z
                funcs={'old':old_run,'projected':projected_run}
                def verify(name,result):assert np.array_equal(np.asarray(result).reshape(-1,lanes),expected[outs]),(case,lanes,name)
                for name,fn in funcs.items():verify(name,fn())
                loops=30 if max(dims)<=4096 else 10
                times={k:[] for k in funcs};digest=hashlib.sha256(expected.tobytes()).hexdigest()
                for rep in range(7):
                    for name in (list(funcs) if rep%2==0 else list(reversed(funcs))):
                        fn=funcs[name];t=time.perf_counter_ns()
                        for _ in range(loops):result=fn()
                        elapsed=(time.perf_counter_ns()-t)/loops;verify(name,result);times[name].append(elapsed)
                        records.append(dict(case=case,density=p,vectors=lanes,input_dim=dims[-1],output_dim=dims[0],input_slots=len(ins),output_slots=len(outs),method=name,repeat=rep,loops=loops,ns_per_batch=elapsed,digest=digest))
                print(case,lanes,len(ins),len(outs),[(name,round(statistics.median(v)/1000,3)) for name,v in times.items()],flush=True)
            for name,ts in prep.items():
                for rep,t in enumerate(ts):records.append(dict(case=case,density=p,vectors=0,input_dim=dims[-1],output_dim=dims[0],input_slots=len(ins),output_slots=len(outs),method=name+'_prepare',repeat=rep,loops=1,ns_per_batch=t,digest=''))
        finally:
            for name,h in handles.items():(free if name=='old' else new_free)(h)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old');p.add_argument('new');p.add_argument('--output',default='csr-chain-mixed-ab.csv');args=p.parse_args();records=run(args.old,args.new)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
