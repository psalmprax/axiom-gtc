"""Paired synthetic decode timings; no pretrained or energy claims."""
import os,time,statistics,json
import torch
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.mixed_decode import NativeMixedDecode

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(2026)
    for n,o in ((64,64),(768,768),(1024,1024),(768,3072)):
        w=torch.randint(-7,8,(o,n)).float()/8
        w[o//2:]=torch.randint(-127,128,(o-o//2,n)).float()/128
        a,b=torch.randn(8,n),torch.randn(9,n)
        p=MixedLinear(w,a,b,atol=.001,rtol=.001);q=NativeMixedDecode(p,os.environ['GTC_NATIVE_LIBRARY'])
        x=torch.randn(1,n)
        torch.testing.assert_close(q.apply(x),p.apply(x),atol=2e-4,rtol=3e-4)
        for _ in range(5):p.apply(x);q.apply(x)
        old,new=[],[]
        for j in range(25):
            for fn,ts in ((p.apply,old),(q.apply,new)) if j%2==0 else ((q.apply,new),(p.apply,old)):
                t=time.perf_counter_ns();fn(x);ts.append(time.perf_counter_ns()-t)
        u,v=statistics.median(old),statistics.median(new)
        print(json.dumps(dict(n=n,o=o,counts=p.counts,storage_bytes=p.storage_bytes,baseline_ns=u,native_ns=v,speedup=u/v)),flush=True)
if __name__=='__main__':main()
