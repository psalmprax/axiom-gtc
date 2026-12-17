"""Matched CPU hybrid latency, signed-row certificate and held-out comparisons."""
import argparse,json,random,statistics,time
import numpy as np
import torch
from axiom_gtc.hybrid_neural import calibrate_hybrid_int4,_Route,compile_frozen_sequential

def main():
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);args=p.parse_args()
    torch.set_num_threads(1);g=torch.Generator().manual_seed(631);rng=random.Random(631)
    def rand(shape,lo=-128,hi=128):return torch.randint(lo,hi,shape,dtype=torch.int8,generator=g)
    print(json.dumps({'torch':torch.__version__,'numpy':np.__version__,'threads':torch.get_num_threads(),'cuda_available':torch.cuda.is_available()}),flush=True)
    for m,n,o,u in ((1,4096,1024,1024),(64,256,512,512),(64,256,512,8),(128,512,1024,16),(450,64,64,64)):
        w=rand((u,n),-7,8)
        if u<o:w=torch.cat((w,-w))[torch.arange(o)%(2*u)]
        a,b,c=[rand((m,n)) for _ in range(3)];t=time.perf_counter_ns();plan,ev=calibrate_hybrid_int4(w,a,b,library=args.library,rounds=5);cold=time.perf_counter_ns()-t
        routes=[_Route(k,w.numpy(),args.library) for k in ('torch','packed','expanded')];fs=[lambda r=r:r.apply(c,0) for r in routes]+[lambda:plan.apply(c)]
        ref=c.long()@w.long().T;times=[[] for _ in fs]
        try:
            for f in fs:torch.testing.assert_close(f(),ref,rtol=0,atol=0)
            for _ in range(11):
                order=list(range(4));rng.shuffle(order)
                for i in order:
                    t=time.perf_counter_ns();z=fs[i]();times[i].append(time.perf_counter_ns()-t);torch.testing.assert_close(z,ref,rtol=0,atol=0)
            print(json.dumps({'shape':[m,n,o],'unique_signed':ev['unique_rows'],'route':ev['route'],'calibration_ms':cold/1e6,'discovery_ms':ev['discovery_ns']/1e6,'setup_ns':ev['setup_ns'],'train_ns':ev['train_ns'],'holdout_ns':ev['holdout_ns'],'torch_packed_expanded_hybrid_us':[statistics.median(v)/1000 for v in times],'torch_packed_expanded_hybrid_bytes':[r.bytes for r in routes]+[plan.storage_bytes]}),flush=True)
        finally:
            plan.close()
            for r in routes:r.close()
    torch.manual_seed(631);nn=torch.nn
    for tied in (True,False):
        l=nn.Linear(512,1024);last=nn.Linear(1024,32)
        if tied:
            with torch.no_grad():l.weight.copy_(l.weight[:16].clone().repeat(64,1))
        model=nn.Sequential(l,nn.ReLU(),last).eval().requires_grad_(False);x=torch.randn(128,512);t=time.perf_counter_ns();compiled,report=compile_frozen_sequential(model);prep=time.perf_counter_ns()-t
        ref=model(x);times=[[],[]]
        for _ in range(11):
            order=[0,1];rng.shuffle(order)
            for i in order:
                t=time.perf_counter_ns();y=(model,compiled)[i](x);times[i].append(time.perf_counter_ns()-t);torch.testing.assert_close(y,ref,atol=3e-6,rtol=3e-5)
        print(json.dumps({'frozen_graph':'repeated' if tied else 'random','compile_ms':prep/1e6,'baseline_hybrid_us':[statistics.median(v)/1000 for v in times],'weight_payload':report}),flush=True)
if __name__=='__main__':main()
