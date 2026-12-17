"""Compare previous NumPy native route to direct Torch pointer route."""
import argparse,importlib.util,json,random,statistics,time
import torch,numpy as np
from axiom_gtc.hybrid_neural import _Route
p=argparse.ArgumentParser();p.add_argument('--previous-source',required=True);p.add_argument('--library',required=True);a=p.parse_args()
spec=importlib.util.spec_from_file_location('axiom_gtc._prior_hybrid',a.previous_source);prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
torch.set_num_threads(1);r=np.random.default_rng(7631);rr=random.Random(631)
for m,n,o in ((1,64,10),(8,128,64),(64,256,512),(1,4096,1024)):
    w=r.integers(-8,8,(o,n),dtype=np.int8);x=torch.from_numpy(r.integers(-128,128,(m,n),dtype=np.int8));ref=(x.long()-7)@torch.from_numpy(w).long().T
    for k in ('packed','expanded'):
        arms=[prev._Route(k,w,a.library),_Route(k,w,a.library)];ts=[[],[]]
        try:
            for _ in range(15):
                order=[0,1];rr.shuffle(order)
                for j in order:
                    t=time.perf_counter_ns();y=arms[j].apply(x,7);ts[j].append(time.perf_counter_ns()-t);torch.testing.assert_close(y,ref,rtol=0,atol=0)
            print(json.dumps({'shape':[m,n,o],'route':k,'previous_direct_us':[round(statistics.median(v)/1000,3) for v in ts]}),flush=True)
        finally:
            for arm in arms:arm.close()
