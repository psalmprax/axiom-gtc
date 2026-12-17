"""Reproduce the CPU trained-model experiment. Optional torch/sklearn/numpy."""
import os,time,statistics,random,json,zlib,resource
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch
from axiom_gtc.neural_backend import NeuralCPU,pack_int4,blocked_attention
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(1);torch.manual_seed(631);r=np.random.default_rng(631);rr=random.Random(631);e=NeuralCPU(os.environ['GTC_NATIVE_LIBRARY'])
checks=0
def check(a,b):
    global checks
    assert np.array_equal(a,b);checks+=1
for d in (1,2,3):
    for i in range(40):
        g=int(r.choice([1,2]));n=2;ci=2*g;co=3*g;shape=(7,)*d;ks=(3,)*d;st=tuple(int(x) for x in r.integers(1,3,d));di=tuple(int(x) for x in r.integers(1,3,d));p=(2,)*d;z=int(r.integers(-5,6));x=r.integers(-127,128,(n,ci,*shape),dtype=np.int8);w=r.integers(-8,8,(co,ci//g,*ks),dtype=np.int8);w[r.random(w.shape)<.8]=0
        f=getattr(torch.nn.functional,f'conv{d}d');ref=f(torch.from_numpy(x).double()-z,torch.from_numpy(w).double(),stride=st,padding=p,dilation=di,groups=g).numpy().astype(np.int64)
        check(e.cross_correlation(x,w,stride=st,padding=p,dilation=di,groups=g,zero_point=z),ref)
for i in range(80):
    n,k,o=map(int,r.integers(1,65,3));x=r.integers(-128,128,(n,k),dtype=np.int8);w=r.integers(-8,8,(o,k),dtype=np.int8);z=int(r.integers(-128,128));check(e.linear_int4(x,pack_int4(w),k,zero_point=z),(x.astype(np.int64)-z)@w.astype(np.int64).T)
for causal in (False,True):
    for block in (1,3,16):
        q,k,v=[torch.randn(2,2,7,5,dtype=torch.float64,requires_grad=True) for _ in range(3)]
        a=blocked_attention(q,k,v,block=block,causal=causal);b=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
        torch.testing.assert_close(a,b);checks+=1
        ga=torch.autograd.grad(a.square().sum(),(q,k,v));gb=torch.autograd.grad(b.square().sum(),(q,k,v))
        for x,y in zip(ga,gb):torch.testing.assert_close(x,y);checks+=1
print(json.dumps({'initial_checks':checks}),flush=True)
def measure(fs,ref,close=False):
    samples=[[] for _ in fs]
    for _ in range(9):
        order=list(range(len(fs)));rr.shuffle(order)
        for i in order:
            t=time.perf_counter_ns();z=fs[i]();samples[i].append((time.perf_counter_ns()-t)/1000)
            if close:torch.testing.assert_close(z,ref,atol=2e-6,rtol=2e-5)
            else:assert np.array_equal(z,ref)
    return [round(statistics.median(v),3) for v in samples]
for d,shape,ks in [(1,(4096,),(31,)),(2,(64,64),(5,5)),(3,(16,16,16),(3,3,3))]:
    for density in (.05,1.):
        x=r.integers(-127,128,(1,4,*shape),dtype=np.int8);w=r.integers(-8,8,(8,4,*ks),dtype=np.int8);w[r.random(w.shape)>density]=0
        f=getattr(torch.nn.functional,f'conv{d}d');pt=lambda:f(torch.from_numpy(x).double(),torch.from_numpy(w).double()).numpy().astype(np.int64);ref=pt();t=measure([lambda:e.cross_correlation(x,w),pt],ref)
        print(json.dumps({'conv':d,'density':density,'nnz':int(np.count_nonzero(w)),'native_us':t[0],'torch_f64_us':t[1]}),flush=True)
X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32);tr,te=train_test_split(np.arange(len(Y)),test_size=.25,random_state=631,stratify=Y)
model=torch.nn.Sequential(torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,10));opt=torch.optim.Adam(model.parameters(),lr=.01)
xt=torch.tensor(X[tr]);yt=torch.tensor(Y[tr]);xe=torch.tensor(X[te]);ye=Y[te]
for epoch in range(40):
    for ix in torch.randperm(len(tr)).split(128):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(model(xt[ix]),yt[ix]);loss.backward();opt.step()
with torch.no_grad():base=model(xe).numpy()
params=[(l.weight.detach().numpy().copy(),l.bias.detach().numpy().copy()) for l in (model[0],model[2])]
qparams=[]
for w,b in params:
    scale=float(np.max(np.abs(w))/7);q=np.clip(np.rint(w/scale),-8,7).astype(np.int8);qparams.append((q,pack_int4(q),scale,b))
from axiom_gtc.structured_linear import Int4Projection
for q,p,s,b in qparams:
    plan=Int4Projection.prepare(q)
    print(json.dumps({'trained_shape':list(q.shape),'unique_rows':int(np.unique(q,axis=0).shape[0]),'packed_bytes':p.nbytes,'plan_bytes':plan.storage_bytes}))
def inference(x,native):
    for i,(q,p,sw,b) in enumerate(qparams):
        sx=max(float(np.max(np.abs(x)))/127,1e-12);qx=np.clip(np.rint(x/sx),-127,127).astype(np.int8)
        acc=e.linear_int4(qx,p,q.shape[1]) if native else qx.astype(np.int64)@q.astype(np.int64).T
        x=(acc*(sx*sw)+b).astype(np.float32)
        if i==0:x=np.maximum(x,0)
    return x
ref=inference(X[te],False);check(inference(X[te],True),ref);ts=measure([lambda:inference(X[te],True),lambda:inference(X[te],False)],ref)
with torch.inference_mode():ts_float=measure([lambda:model(torch.from_numpy(X[te])).numpy()],base)[0]
raw=b''.join(w.tobytes() for w,b in params);compressed=zlib.compress(raw);assert zlib.decompress(compressed)==raw
print(json.dumps({'model':'digits MLP 64-64-10','train':len(tr),'test':len(te),'float_correct':int((base.argmax(1)==ye).sum()),'quant_correct':int((ref.argmax(1)==ye).sum()),'quant_prediction_agreement':int((ref.argmax(1)==base.argmax(1)).sum()),'float_weight_bytes':len(raw),'lossless_zlib_bytes':len(compressed),'int8_weight_bytes':sum(q.nbytes for q,p,s,b in qparams),'int4_weight_bytes':sum(p.nbytes for q,p,s,b in qparams),'bias_bytes':sum(b.nbytes for q,p,s,b in qparams),'scale_bytes':8*len(qparams),'float_torch_batch_us':ts_float,'native_batch_us':ts[0],'numpy_batch_us':ts[1],'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
for n in (256,1024):
    q,k,v=[torch.randn(1,2,n,32) for _ in range(3)];ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
    t=measure([lambda:blocked_attention(q,k,v,block=64,causal=True),lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)],ref,True)
    print(json.dumps({'attention':n,'blocked_us':t[0],'sdpa_us':t[1],'tile_score_entries':2*64*n,'full_score_entries':2*n*n}),flush=True)
print(json.dumps({'total_checks':checks}))
