import json,time,statistics,random,os
from contextlib import ExitStack
import numpy as np,torch
from axiom_gtc.structure_search import KronProjection,BlockProjection
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.causal_cache import CausalKeyCache,native_causal_groups
from axiom_gtc.neural_parity import Packed4,CompiledInt4Graph
from axiom_gtc.native_graph import NativeInt4Graph
from axiom_gtc.neural_backend import pack_int4
from axiom_gtc.whole_graph import compile_shared_graph
from axiom_gtc.hierarchical_training import kron_linear
torch.set_num_threads(1);torch.manual_seed(631);r=np.random.default_rng(631);rr=random.Random(631)
def measure(fs,ref,atol=0,rtol=0,rounds=9):
    ts=[[] for f in fs]
    for _ in range(rounds):
        order=list(range(len(fs)));rr.shuffle(order)
        for i in order:
            t=time.perf_counter_ns();y=fs[i]();ts[i].append(time.perf_counter_ns()-t);torch.testing.assert_close(torch.as_tensor(y),torch.as_tensor(ref),atol=atol,rtol=rtol)
    return [round(statistics.median(t)/1000,3) for t in ts]
for rows,a,b,c,d in ((1,32,32,32,32),(32,32,16,32,32),(128,32,16,32,32)):
    w=torch.from_numpy(np.kron(r.integers(-2,3,(a,b),dtype=np.int8),r.integers(-2,3,(c,d),dtype=np.int8)));x=torch.randint(-128,128,(rows,b*d),dtype=torch.int8);wt=w.T.contiguous();ref=x.long()@w.long().T;t=time.perf_counter_ns();p=KronProjection(w);setup=time.perf_counter_ns()-t
    print(json.dumps({'kron':[rows,b*d,a*c],'setup_ms':setup/1e6,'torch_int8_kron_us':measure([lambda:torch._int_mm(x,wt).long(),lambda:p.apply(x)],ref),'dense_bytes':w.numel(),'factor_bytes':p.storage_bytes}),flush=True)
for rows in (1,32,128):
    with ExitStack() as stack:
        layers=[]
        for _ in range(8):
            w=r.integers(-8,8,(64,64),dtype=np.int8);p=stack.enter_context(Packed4(os.environ['GTC_NATIVE_LIBRARY'],pack_int4(w),64));layers.append((p,r.integers(-200,200,64,dtype=np.int32),7,0,0,True))
        a=CompiledInt4Graph(layers);b=NativeInt4Graph(layers);x=r.integers(-128,128,(rows,64),dtype=np.int8);ref=a.apply(x)
        print(json.dumps({'graph_rows':rows,'layers':8,'old_native_us':measure([lambda:a.apply(x),lambda:b.apply(x)],ref)}),flush=True)
for n,u in ((256,8),(1024,8),(1024,1024)):
    q=torch.randn(n,64,dtype=torch.float64);k=torch.randn(u,64,dtype=torch.float64)[torch.arange(n)%u];v=torch.randn(n,64,dtype=torch.float64)
    def baseline():return torch.stack([torch.nn.functional.scaled_dot_product_attention(q[i:i+1][None,None],k[:i+1][None,None],v[:i+1][None,None])[0,0,0] for i in range(n)])
    def cache():
        p=CausalKeyCache(64,64,max_tokens=n);y=torch.stack([p.step(q[i],k[i],v[i]) for i in range(n)]);return y,p
    ref=baseline();p=cache()[1];t=measure([baseline,lambda:cache()[0],lambda:native_causal_groups(os.environ['GTC_NATIVE_LIBRARY'],q,k,v)[0],lambda:torch.nn.functional.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],is_causal=True)[0,0]],ref,atol=1e-11,rtol=1e-11,rounds=5)
    print(json.dumps({'causal':[n,u],'decode_python_native_prefill_us':t,'dense_tensor_bytes':n*128*8,'group_tensor_bytes':p.allocated_tensor_bytes,'group_logical_bytes':p.logical_bytes}),flush=True)
w=torch.randn(128,256);w[:32]=torch.randint(-7,8,(32,256)).float()/8;a,b,c=[torch.randn(64,256) for _ in range(3)];p=MixedLinear(w,a,b,atol=.05,rtol=.02);ref=c@w.T;z=p.apply(c);print(json.dumps({'mixed_counts':p.counts,'mixed_bytes':p.storage_bytes,'dense_bytes':w.numel()*4,'third_max_error':float((z-ref).abs().max()),'third_fraction_within':float(((z-ref).abs()<=.05+.02*ref.abs()).float().mean())}),flush=True)
