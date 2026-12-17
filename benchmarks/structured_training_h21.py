"""Matched-initial-function structured vs dense training pilot; not equivalent updates."""
import json,statistics,time
import torch
from axiom_gtc.hierarchical_training import kron_linear

def main():
    torch.manual_seed(616);torch.set_num_threads(1)
    n=16;batch=64
    a0=torch.randn(n,n)/n**.5;b0=torch.randn(n,n)/n**.5
    target=torch.kron(torch.randn(n,n)/n**.5,torch.randn(n,n)/n**.5)
    x=torch.randn(512,n*n);y=x@target.T;ev=torch.randn(128,n*n);ey=ev@target.T
    results={}
    for arm in ('dense','structured'):
        if arm=='dense':
            w=torch.nn.Parameter(torch.kron(a0,b0));params=[w];fn=lambda x:x@w.T
        else:
            a=torch.nn.Parameter(a0.clone());b=torch.nn.Parameter(b0.clone());params=[a,b];fn=lambda x:kron_linear(x,a,b)
        torch.testing.assert_close(fn(ev),ev@torch.kron(a0,b0).T,atol=1e-5,rtol=1e-4)
        opt=torch.optim.SGD(params,lr=.05);times=[]
        for i in range(64):
            j=i%(len(x)//batch);xx=x[j*batch:(j+1)*batch];yy=y[j*batch:(j+1)*batch]
            t=time.perf_counter_ns();opt.zero_grad(set_to_none=True);loss=(fn(xx)-yy).square().mean();loss.backward();opt.step()
            if i>=4:times.append(time.perf_counter_ns()-t)
        with torch.no_grad():mse=float((fn(ev)-ey).square().mean())
        if not torch.isfinite(torch.tensor(mse)):raise RuntimeError('training diverged')
        results[arm]=dict(parameters=sum(p.numel() for p in params),median_step_ns=statistics.median(times),holdout_mse=mse)
    print(json.dumps(dict(results=results,steps=64,batch=batch,same_initial_function=True,updates_equivalent=False,synthetic=True)),flush=True)
if __name__=='__main__':main()
