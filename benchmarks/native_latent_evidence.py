"""Matched native latent LM and PyTorch cached-decode comparison."""
import os,json,time,statistics
import numpy as np
import torch
from axiom_gtc.compressed_lm import CompressedLM
from axiom_gtc.native_latent_lm import NativeLatentLM
from torch.nn import functional as F
def main():
    torch.set_num_threads(1);torch.manual_seed(2026)
    for d,r,m in ((32,8,16),(64,16,32)):
        model=CompressedLM(256,128,d,2,r,m,128).eval().requires_grad_(False)
        ids=np.random.default_rng(42).integers(0,256,64,dtype=np.int64)
        op=NativeLatentLM(model,os.environ['GTC_NATIVE_LIBRARY'])
        def native_full():
            op.reset();return op.run(ids)
        def torch_full():return model(torch.from_numpy(ids)[None])[0].numpy()
        def native_decode():
            op.reset();op.run(ids[:32],last_only=True)
            out=[]
            for j in range(32,64):
                t=time.perf_counter_ns();y=op.run(ids[j:j+1],last_only=True);out.append((time.perf_counter_ns()-t,y))
            return out
        def torch_decode():
            caches=[b.attention.cache(1,128) for b in model.blocks]
            def token(i):
                x=model.embedding(torch.tensor([[ids[i]]]))+model.position(torch.tensor([i]))
                for b,c in zip(model.blocks,caches):
                    x=x+c.step(b.norm1(x));x=x+b.down(F.gelu(b.up(b.norm2(x))))
                return F.linear(model.norm(x),model.embedding.weight)[0].numpy()
            for j in range(32):token(j)
            out=[]
            for j in range(32,64):
                t=time.perf_counter_ns();y=token(j);out.append((time.perf_counter_ns()-t,y))
            return out
        with torch.no_grad():
            y=torch_full();z=native_full();np.testing.assert_allclose(z,y,atol=5e-5,rtol=5e-5)
            a,b=native_decode(),torch_decode()
            np.testing.assert_allclose(np.concatenate([v for _,v in a]),np.concatenate([v for _,v in b]),atol=5e-5,rtol=5e-5)
            times={'native':[],'torch':[]};dec={'native':[],'torch':[]}
            for i in range(7):
                for name,fn,df in ([('native',native_full,native_decode),('torch',torch_full,torch_decode)] if i%2==0 else [('torch',torch_full,torch_decode),('native',native_full,native_decode)]):
                    t=time.perf_counter_ns();fn();times[name].append(time.perf_counter_ns()-t);dec[name].extend(t for t,_ in df())
        print(json.dumps(dict(kind='native_latent_lm',width=d,rank=r,weight_bytes=op.weight_bytes,cache_bytes=op.cache_bytes,max_abs_error=float(np.max(np.abs(y-z))),prefill_median_ns={k:statistics.median(v) for k,v in times.items()},decode_median_ns={k:statistics.median(v) for k,v in dec.items()},prefill_tokens=64,decode_samples_per_arm=224)),flush=True);op.close()
if __name__=='__main__':
    main()
    if os.environ.get('GTC_RUST_LATENT_LIBRARY'):
        os.environ['GTC_NATIVE_LIBRARY']=os.environ['GTC_RUST_LATENT_LIBRARY']
        print(json.dumps({'backend':'rust'}),flush=True)
        main()
