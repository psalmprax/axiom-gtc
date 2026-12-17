"""Measured exact shared projection and compressed architecture fixtures."""
import json,statistics,time
import numpy as np
import torch
from axiom_gtc.compressed_graph import SharedProjectionProgram
from axiom_gtc.adaptive_tensor import HybridMatrix,discover_lowrank
from axiom_gtc.compressed_lm import CompressedLM
from axiom_gtc.identity_saturation import optimize

def time_routes(routes,repeats=31):
    times={k:[] for k in routes};keys=list(routes)
    for fn in routes.values():
        for _ in range(3):fn()
    for i in range(repeats):
        for k in keys[i%len(keys):]+keys[:i%len(keys)]:
            t=time.perf_counter_ns();routes[k]();times[k].append(time.perf_counter_ns()-t)
    return {k:statistics.median(v) for k,v in times.items()}
def main():
    rng=np.random.default_rng(77);torch.manual_seed(77);torch.set_num_threads(1)
    w=rng.integers(-4,5,(32,64),dtype=np.int8);w[:,:48]=1;v=w.copy();v[:,0]=2
    x=rng.integers(-128,128,(32,64),dtype=np.int64)
    t=time.perf_counter_ns();g=SharedProjectionProgram((w,v));setup=time.perf_counter_ns()-t
    ww,vv=w.astype(np.int64),v.astype(np.int64)
    for a,b in zip(g.apply(x),(x@ww.T,x@vv.T)):np.testing.assert_array_equal(a,b)
    print(json.dumps(dict(kind='shared_projection',separate_ops=g.separate_ops,shared_ops=g.shared_ops,setup_ns=setup,median_ns=time_routes({'numpy':lambda:(x@ww.T,x@vv.T),'native':lambda:g.apply(x)}),exact=True)),flush=True);g.close()
    w=rng.integers(-8,9,(256,256),dtype=np.int16);w[:192,4:]=0
    x=rng.integers(-128,128,(16,256),dtype=np.int16);h=HybridMatrix(w);ww=w.astype(np.int64);xx=x.astype(np.int64)
    np.testing.assert_array_equal(h.apply(x),xx@ww.T)
    print(json.dumps(dict(kind='hybrid_matrix',stored_bytes=h.storage_bytes,dense_bytes=w.nbytes,median_ns=time_routes({'dense':lambda:xx@ww.T,'hybrid':lambda:h.apply(x)}),exact=True)),flush=True)
    # Both architectures have the same topology and training task, but different
    # widths and capacity. This is not a same-capacity dense oracle.
    train=torch.randint(0,32,(128,24));train[:,1:]=(train[:,:1]+torch.arange(1,24))%32
    hold=torch.randint(0,32,(64,24));hold[:,1:]=(hold[:,:1]+torch.arange(1,24))%32
    for width in (64,16):
        model=CompressedLM(32,64,width,2,width//4,width//2,32);opt=torch.optim.AdamW(model.parameters(),lr=.005)
        ts=[]
        for i in range(64):
            x=train[(i*8)%128:(i*8)%128+8];t=time.perf_counter_ns();y=model(x);loss=torch.nn.functional.cross_entropy(y[:,:-1].reshape(-1,32),x[:,1:].reshape(-1));opt.zero_grad();loss.backward();opt.step();ts.append(time.perf_counter_ns()-t)
        with torch.no_grad():
            z=model(hold)[:,:-1];acc=float((z.argmax(-1)==hold[:,1:]).float().mean());loss=float(torch.nn.functional.cross_entropy(z.reshape(-1,32),hold[:,1:].reshape(-1)))
        print(json.dumps(dict(kind='compressed_lm_training',width=width,parameters=sum(p.numel() for p in model.parameters()),median_step_ns=statistics.median(ts[8:]),heldout_accuracy=acc,heldout_nll=loss,training_steps=64,heldout_sequences=64)),flush=True)
if __name__=='__main__':main()
