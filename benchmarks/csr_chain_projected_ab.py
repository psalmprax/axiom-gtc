"""Compare dense and fixed-coordinate projected endpoint chains; prepacked inputs."""
from csr_chain_batch_ab import *

CASES_PROJECTED=[('wide',0.001,[10000]*3),('wide4096',0.02,[4096]*4),('rectangular-wide',0.0005,[20000,1000,30000]),('wide100k',0.00001,[100000]*3),('small',1,[64]*5),('dense-row',20,[128]*4),('empty',0,[2048]*3)]

def projected_bind(path):
    lib=C.CDLL(str(Path(path).resolve()))
    create=lib.gtc_csr_chain_projected_create
    create.argtypes=[SZ,PS,C.POINTER(PU),C.POINTER(PU),C.POINTER(PI),PS,C.c_uint64,C.POINTER(H),PS];create.restype=C.c_int
    coord=lib.gtc_csr_chain_projected_coordinates
    coord.argtypes=[H,PU,SZ,PU,SZ,PS,PS];coord.restype=C.c_int
    execute=lib.gtc_csr_chain_projected_execute
    execute.argtypes=[H,PI,SZ,SZ,C.c_uint64,PI,SZ];execute.restype=C.c_int
    return create,coord,execute

def coordinates(coord,h):
    ni,no=SZ(),SZ();assert coord(h,None,0,None,0,C.byref(ni),C.byref(no))==0
    i=(U32*ni.value)();o=(U32*no.value)();assert coord(h,i,len(i),o,len(o),C.byref(ni),C.byref(no))==0
    return list(i),list(o)

def run(old,new):
    require_scipy()
    _,create,_,free=plan_bind(old);old_batch=batch_bind(old)
    _,new_create_dense,_,new_free=plan_bind(new);new_batch=batch_bind(new)
    create_proj,coord,execute=projected_bind(new)
    records=[]
    for case,p,dims in CASES_PROJECTED:
        mats,vector=fixture(dims,p,72831+sum(dims));data,args=descriptors(dims,mats);work=args[-1]
        handles={};prep={}
        try:
            for name,cr,fr in [('old',create,free),('dense',new_create_dense,new_free),('projected',create_proj,new_free)]:
                prep[name]=[]
                for _ in range(7):
                    h=H();pay=SZ();t=time.perf_counter_ns();assert cr(*args,C.byref(h),C.byref(pay))==0;prep[name].append(time.perf_counter_ns()-t);fr(h)
                h=H();pay=SZ();assert cr(*args,C.byref(h),C.byref(pay))==0;handles[name]=h
            ins,outs=coordinates(coord,handles['projected']);assert ins==sorted({j for (_,j),v in mats[-1]})
            active=sorted({i for (i,_),v in mats[0]});assert outs==(active if len(active)<=dims[0]//4 else list(range(dims[0])))
            sm=[csr_matrix((np.array(v,dtype=np.int64),np.array(ci,dtype=np.int32),np.array(rp,dtype=np.int32)),shape=(m,n)) for m,n,(rp,ci,v,_) in zip(dims,dims[1:],data)]
            for lanes in (4,16):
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
                packed=np.ascontiguousarray(x[ins]);dense=(I64*x.size).from_buffer(x);px=(I64*packed.size).from_buffer(packed)
                y=(I64*(dims[0]*lanes))();z=(I64*(len(outs)*lanes))()
                def old_run():
                    assert old_batch(handles['old'],dense,lanes,len(dense),work*lanes,y,len(y))==0
                    return y
                def dense_run():
                    assert new_batch(handles['dense'],dense,lanes,len(dense),work*lanes,y,len(y))==0
                    return y
                def projected_run():
                    assert execute(handles['projected'],px,lanes,len(px),work*lanes,z,len(z))==0
                    return z
                def scipy_run():
                    b=x
                    for a in reversed(sm):b=a@b
                    return b
                funcs={'old':old_run,'dense':dense_run,'projected':projected_run,'scipy':scipy_run}
                def verify(name,result):assert np.array_equal(np.asarray(result).reshape(-1,lanes),expected[outs] if name=='projected' else expected),(case,lanes,name)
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old');p.add_argument('new');p.add_argument('--output',default='csr-chain-projected-ab.csv');args=p.parse_args();records=run(args.old,args.new)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
