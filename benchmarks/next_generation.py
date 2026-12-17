"""Paired CPU arithmetic, kernel, latent attention and sparse quantum evidence."""
import json,os,statistics,time
from dataclasses import asdict
import numpy as np
import torch
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.packed_batch import PackedBatch
from axiom_gtc.packed_tiled import PackedTiled
from axiom_gtc.route_feedback import calibrate_routes
from axiom_gtc.linear_circuit import synthesize_linear
from axiom_gtc.native_circuit import NativeLinearCircuit
from axiom_gtc.compiled_circuit import CompiledLinearCircuit
from axiom_gtc.tensor_portfolio import discover_portfolio
from axiom_gtc.latent_transformer import LatentAttention
from axiom_gtc.sparse_quantum import SparseQuantum

def timings(routes,rounds=15):
    samples={k:[] for k in routes};keys=list(routes)
    for fn in routes.values():
        for _ in range(3):fn()
    for i in range(rounds):
        for k in keys[i%len(keys):]+keys[:i%len(keys)]:
            t=time.perf_counter_ns();routes[k]();samples[k].append(time.perf_counter_ns()-t)
    return {k:statistics.median(v) for k,v in samples.items()}

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(760)
    lib=os.environ['GTC_NATIVE_LIBRARY']
    for n,o in ((256,256),(768,768),(1024,1024)):
        w=torch.randint(-7,8,(o,n)).float()/8
        w[o//2:]=torch.randint(-127,128,(o-o//2,n)).float()/128
        a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.001,rtol=.001)
        batch=PackedBatch(p,lib,max_rows=32);tile=PackedTiled(p,lib)
        for r in (1,4,16,32):
            x,h,ev=(torch.randn(r,n) for _ in range(3))
            for fn in (batch.apply,tile.apply):torch.testing.assert_close(fn(ev),p.apply(ev),rtol=3e-4,atol=2e-4)
            xnp=ev.numpy();wnp=w.numpy()
            selected,profile=calibrate_routes(p.apply,{'batch':batch.apply,'tiled':tile.apply,'torch_fp32':lambda x:x@w.T},x,h,rounds=7)
            torch.testing.assert_close(selected(ev),p.apply(ev),rtol=3e-4,atol=2e-4)
            compressed,cp=calibrate_routes(p.apply,{'batch':batch.apply,'tiled':tile.apply,'torch_fp32':lambda x:x@w.T},x,h,rounds=7,extra_bytes={'reference':0,'batch':batch.workspace_bytes,'tiled':0,'torch_fp32':w.numel()*4},max_extra_bytes=batch.workspace_bytes)
            torch.testing.assert_close(compressed(ev),p.apply(ev),rtol=3e-4,atol=2e-4)
            ns=timings({'torch_fp32':lambda:ev@w.T,'numpy_fp32':lambda:xnp@wnp.T,'expanded':lambda:p.apply(ev),'batch':lambda:batch.apply(ev),'tiled':lambda:tile.apply(ev),'selected':lambda:selected(ev)})
            print(json.dumps(dict(kind='packed',shape=[r,n,o],counts=p.counts,bytes=p.storage_bytes,dense_bytes=w.numel()*4,median_ns=ns,selected=profile['selected'],compressed_selected=cp['selected'],tiled_vs_dense_max_error=float((tile.apply(ev)-ev@w.T).abs().max()),torch=torch.__version__,numpy=np.__version__)),flush=True)
    rng=np.random.default_rng(42);w=np.zeros((32,32),np.int8);w[:,:16]=1;w[:,16:]=rng.integers(-2,3,(32,16),dtype=np.int8);c=synthesize_linear(w);x=rng.integers(-127,128,32).tolist()
    native=NativeLinearCircuit(w,c,lib);xx=rng.integers(-127,128,(32,32),dtype=np.int64);np.testing.assert_array_equal(native.apply(xx),xx@w.astype(np.int64).T)
    t=time.perf_counter_ns();compiled=CompiledLinearCircuit(w,c);compile_ns=time.perf_counter_ns()-t;ww=w.astype(np.int64).T
    np.testing.assert_array_equal(compiled.apply(xx),xx@ww)
    cn=timings({'numpy_i64':lambda:xx@ww,'native_circuit':lambda:native.apply(xx),'compiled_circuit':lambda:compiled.apply(xx)})
    dense_ops=sum(max(0,int(np.count_nonzero(row))-1)+int(np.count_nonzero((row!=0)&(row!=1))) for row in w)
    print(json.dumps(dict(kind='circuit',median_ns=cn,compile_ns=compile_ns,compiled_binary_bytes=compiled.binary_bytes,encoded_bytes=native.encoded_bytes,dense_scalar_ops=dense_ops,circuit_ops=c.operations,verified=c.verify(w),same_output=c.apply(x)==tuple(map(int,w.astype(np.int64)@x)))),flush=True)
    a=np.tile(np.array([1,-1,2,0],np.int8),2);b=np.tile(np.array([0,1,1,-1],np.int8),2);v=a[:,None,None]*a[None,:,None]*b[None,None,:]+b[:,None,None]*b[None,:,None]*a[None,None,:]
    p=discover_portfolio(v,max_rank=2);print(json.dumps(dict(kind='tensor_portfolio',route=p['route'],dense_bytes=p['dense_bytes'],logical_payload_bytes=p['logical_payload_bytes'])),flush=True)
    with torch.no_grad():
        for d,r,n in ((128,16,128),(256,32,256)):
            m=LatentAttention(d,r).eval();x=torch.randn(1,n,d)
            torch.testing.assert_close(m(x),m.dense_oracle(x),rtol=3e-4,atol=2e-4)
            c=m.cache(1,n)
            ns=timings({'latent':lambda:m(x),'dense_factor_oracle':lambda:m.dense_oracle(x)})
            y=torch.cat([c.step(x[:,i:i+1]) for i in range(n)],1);torch.testing.assert_close(y,m(x),rtol=3e-4,atol=2e-4)
            print(json.dumps(dict(kind='latent',width=d,rank=r,tokens=n,cache_bytes=c.allocated_bytes,dense_cache_bytes=2*n*d*4,median_ns=ns)),flush=True)
    q=SparseQuantum(60,max_support=2).gate('H',0)
    for i in range(1,60):q.gate('CNOT',0,i)
    print(json.dumps(dict(kind='quantum',qubits=60,nonzero_amplitudes=q.support,dense_amplitudes=1<<60,norm_exact=sum(q.probabilities().values())==1)),flush=True)
if __name__=='__main__':main()
