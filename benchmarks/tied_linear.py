"""Synthetic exact repeated rows and first-order tied-gradient comparison."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch,time,statistics,random,json
from axiom_gtc.structured_linear import Int4Projection,TiedCPU,tied_linear_torch
from axiom_gtc.neural_backend import NeuralCPU,pack_int4
torch.set_num_threads(1);torch.manual_seed(631);r=np.random.default_rng(631);rr=random.Random(631);n=NeuralCPU(os.environ['GTC_NATIVE_LIBRARY']);b=TiedCPU(os.environ['GTC_NATIVE_LIBRARY']);checks=0
for _ in range(80):
    rows,features,u=map(int,r.integers(1,17,3));o=u*3;ids=r.integers(0,u,o,dtype=np.int64);w=r.integers(-8,8,(u,features),dtype=np.int8)[ids];x=r.integers(-128,128,(2,rows,features),dtype=np.int8);p=Int4Projection.prepare(w);assert np.array_equal(p.apply(n,x,zero_point=7),(x.astype(np.int64)-7)@w.astype(np.int64).T);checks+=1
    a=torch.randn(rows,features,dtype=torch.float64,requires_grad=True);v=torch.randn(u,features,dtype=torch.float64,requires_grad=True);i=torch.from_numpy(ids)
    y=tied_linear_torch(a,v,i,backend=b);ref=torch.nn.functional.linear(a,v.index_select(0,i));torch.testing.assert_close(y,ref);checks+=1
    dy=torch.randn_like(y);g=torch.autograd.grad(y,(a,v),dy);rg=torch.autograd.grad(ref,(a,v),dy)
    for g0,g1 in zip(g,rg):torch.testing.assert_close(g0,g1);checks+=1
print(json.dumps({'checks':checks}))
for rows,features,u,o in ((64,256,8,512),(128,512,16,1024),(64,256,256,256)):
    ids=np.arange(o)%u;w=r.integers(-8,8,(u,features),dtype=np.int8)[ids];x=r.integers(-128,128,(rows,features),dtype=np.int8);p=Int4Projection.prepare(w);packed=pack_int4(w);ref=n.linear_int4(x,packed,features);t=[[],[]]
    for _ in range(9):
        order=[0,1];rr.shuffle(order)
        for j in order:
            s=time.perf_counter_ns();y=(lambda:n.linear_int4(x,packed,features),lambda:p.apply(n,x))[j]();t[j].append((time.perf_counter_ns()-s)/1000);assert np.array_equal(y,ref)
    print(json.dumps({'int4_projection':[rows,features,u,o],'dense_bytes':packed.nbytes,'plan_bytes':p.storage_bytes,'dense_us':statistics.median(t[0]),'plan_us':statistics.median(t[1])}))
for rows,features,u,o in ((64,256,8,512),(128,512,16,1024)):
    a=torch.randn(rows,features,dtype=torch.float64,requires_grad=True);w=torch.randn(u,features,dtype=torch.float64,requires_grad=True);i=torch.arange(o)%u;dy=torch.randn(rows,o,dtype=torch.float64)
    def run(j):
        y=(torch.nn.functional.linear(a,w.index_select(0,i)) if j==0 else tied_linear_torch(a,w,i,backend=b if j==2 else None));return y,torch.autograd.grad(y,(a,w),dy)
    ref=run(0);t=[[],[],[]]
    for _ in range(9):
        order=[0,1,2];rr.shuffle(order)
        for j in order:
            s=time.perf_counter_ns();y,g=run(j);t[j].append((time.perf_counter_ns()-s)/1000);torch.testing.assert_close(y,ref[0]);torch.testing.assert_close(g[0],ref[1][0]);torch.testing.assert_close(g[1],ref[1][1])
    print(json.dumps({'training':[rows,features,u,o],'expanded_us':statistics.median(t[0]),'tied_torch_us':statistics.median(t[1]),'tied_native_us':statistics.median(t[2])}))
