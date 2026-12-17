import json,random,statistics,time,os
import torch,numpy as np
from axiom_gtc.hybrid_plan import ReusableProjection
from axiom_gtc.hybrid_neural import _Route

torch.set_num_threads(1);r=np.random.default_rng(7631);rr=random.Random(631)
def bench(fs,ref):
    times=[[] for _ in fs]
    for _ in range(13):
        order=list(range(len(fs)));rr.shuffle(order)
        for i in order:
            t=time.perf_counter_ns();y=fs[i]();times[i].append(time.perf_counter_ns()-t);torch.testing.assert_close(y,ref,rtol=0,atol=0)
    return [round(statistics.median(t)/1000,3) for t in times]
for rows,n,o,k in ((1,512,512,4),(32,512,1024,8),(128,512,1024,8),(64,256,512,0)):
    if k:
        w=r.integers(0,2,(o,k),dtype=np.int8)@r.integers(-1,2,(k,n),dtype=np.int8);w=np.clip(w,-8,7).astype(np.int8)
    else:w=r.integers(-8,8,(o,n),dtype=np.int8)
    w=torch.from_numpy(w);x=torch.from_numpy(r.integers(-128,128,(rows,n),dtype=np.int8));ref=x.long()@w.long().T
    t=time.perf_counter_ns();plan=ReusableProjection(w);setup=time.perf_counter_ns()-t
    lib=os.environ['GTC_NATIVE_LIBRARY'];arms=[_Route(kind,w.numpy(),lib) for kind in ('torch','packed','expanded')]
    try:
        times=bench([lambda a=a:a.apply(x,0) for a in arms]+[lambda:plan.apply(x)],ref)
        print(json.dumps({'shape':[rows,n,o],'rank_target':k,'route':plan.route,'setup_ms':setup/1e6,'torch_packed_expanded_reusable_us':times,'payload_bytes':[a.bytes for a in arms]+[plan.storage_bytes]}),flush=True)
    finally:
        for a in arms:a.close()
        plan.close()
