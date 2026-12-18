"""Bounded exact-real GPT-NeoX interval oracle, independent of native code.

Even rotary dimensions 2..8, fixed short sequence, tiny frozen
FP32 model. Recorded-output bounds do not prove compiler or future runs.
"""
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
from .interval_transformer import Interval,outward,isum,gelu,softmax,layernorm

def _trig_at(x):
    n=24
    c=sum(((-1)**k*x**(2*k)/factorial(2*k) for k in range(n+1)),F(0))
    s=sum(((-1)**k*x**(2*k+1)/factorial(2*k+1) for k in range(n+1)),F(0))
    # Taylor remainder: derivatives of sin/cos are bounded by one.
    rc=x**(2*n+2)/factorial(2*n+2);rs=x**(2*n+3)/factorial(2*n+3)
    return c,rc,s,rs

@lru_cache(maxsize=128)
def rotary_frequency(theta,rot,j):
    """Enclose theta^(-2*j/rot) by exact rational power comparisons."""
    if type(theta) is not F or not 1<=theta<=10**8 or type(rot) is not int or rot not in (2,4,6,8) or type(j) is not int or not 0<=j<rot//2:raise ValueError('rotary frequency domain')
    if not j:return Interval.point(1)
    # Grid bisection: y^rot * theta^(2*j) <= 1 iff y <= target.
    grid=1<<64;lo,hi=0,grid;power=theta**(2*j)
    while hi-lo>1:
        m=(lo+hi)//2
        if F(m,grid)**rot*power<=1:lo=m
        else:hi=m
    return Interval(F(lo,grid),F(hi,grid))

@lru_cache(maxsize=512)
def rotary_interval(t,theta,rot,j):
    if type(t) is not int or not 0<=t<=3:raise ValueError('rotary position domain')
    freq=rotary_frequency(theta,rot,j)
    l,u=t*freq.lo,t*freq.hi;mid=(l+u)/2;radius=(u-l)/2
    c,rc,s,rs=_trig_at(mid)
    # Both functions are 1-Lipschitz. Add the argument enclosure
    # to the exact Taylor remainder, not a floating-point estimate.
    return outward(c-rc-radius,c+rc+radius),outward(s-rs-radius,s+rs+radius)

def unit_rope(t):return rotary_interval(t,F(1),2,0)

def certify_neox_sequence(model,ids):
    import torch
    from transformers import GPTNeoXForCausalLM
    if type(model) is not GPTNeoXForCausalLM or model.training or any(p.requires_grad or p.dtype!=torch.float32 or p.device.type!='cpu' or not torch.isfinite(p).all().item() for p in model.parameters()):raise ValueError('frozen CPU FP32 NeoX')
    c=model.config;d=c.hidden_size;h=c.num_attention_heads;vocab=c.vocab_size
    if not 4<=d<=8 or not 1<=h<=d or d%h or int(d//h*c.rotary_pct) not in (2,4,6,8) or c.hidden_act!='gelu' or getattr(c,'rope_scaling',None) is not None or not 1<=c.num_hidden_layers<=2 or not d<=c.intermediate_size<=16 or not 2<=vocab<=32 or type(ids) is not tuple or not 1<=len(ids)<=min(4,c.max_position_embeddings) or any(type(i) is not int or not 0<=i<vocab for i in ids):raise ValueError('bounded NeoX domain')
    hd=d//h;rot=int(hd*c.rotary_pct);theta=F(float(c.rotary_emb_base));scale=Interval.point(1)/Interval.point(hd).sqrt()
    if rot>hd or not 1<=theta<=10**8:raise ValueError('rotary configuration')
    def rational(t):return tuple(F(float(z)) for z in t.detach().tolist())
    def vec(t):return tuple(Interval.point(z) for z in rational(t))
    def linear(rows,mod):
        w=tuple(vec(z) for z in mod.weight);bias=None if mod.bias is None else vec(mod.bias)
        def row(x):
            z=tuple(isum(a*b for a,b in zip(x,y)) for y in w)
            return z if bias is None else tuple(a+b for a,b in zip(z,bias))
        return tuple(row(x) for x in rows)
    def norm(rows,mod):
        g,b=rational(mod.weight),rational(mod.bias);eps=F(float(mod.eps))
        return tuple(layernorm(x,g,b,eps) for x in rows)
    def plus(x,y):return tuple(tuple(a+b for a,b in zip(p,q)) for p,q in zip(x,y))
    def rope(x,t):
        left=[];right=[];half=rot//2
        for j in range(half):
            a,b=rotary_interval(t,theta,rot,j)
            left.append(x[j]*a-x[j+half]*b);right.append(x[j+half]*a+x[j]*b)
        return tuple(left+right)+x[rot:]
    x=tuple(vec(model.gpt_neox.embed_in.weight[i]) for i in ids)
    for block in model.gpt_neox.layers:
        qkv=linear(norm(x,block.input_layernorm),block.attention.query_key_value)
        keys=[];values=[];queries=[]
        for t,row in enumerate(qkv):
            q=[];k=[];v=[]
            for j in range(h):
                a=j*3*hd
                q.append(rope(row[a:a+hd],t));k.append(rope(row[a+hd:a+2*hd],t));v.append(row[a+2*hd:a+3*hd])
            queries.append(q);keys.append(k);values.append(v)
        z=[]
        for t,query in enumerate(queries):
            row=[]
            for j,q in enumerate(query):
                scores=tuple(isum(a*b for a,b in zip(q,keys[i][j]))*scale for i in range(t+1))
                p=softmax(scores)
                row.extend(isum(p[i]*values[i][j][k] for i in range(t+1)) for k in range(hd))
            z.append(tuple(row))
        att=linear(tuple(z),block.attention.dense)
        base=x if c.use_parallel_residual else plus(x,att)
        hidden=linear(norm(base,block.post_attention_layernorm),block.mlp.dense_h_to_4h)
        mlp=linear(tuple(tuple(gelu(a) for a in row) for row in hidden),block.mlp.dense_4h_to_h)
        x=plus(plus(x,att),mlp)
    return linear(norm(x,model.gpt_neox.final_layer_norm),model.embed_out)

def check_neox_output(model,ids,output,*,budget=F(1,10000)):
    from .native_receipt import check_output
    intervals=certify_neox_sequence(model,ids)
    return dict(**check_output(intervals,output,budget),scope='observed bounded NeoX output versus exact-real rational interval, rotary dimensions 2..8')

def _neox_digest(model):
    """Bind the mathematical reference configuration and parameter bytes."""
    import hashlib,json
    c=model.config
    meta=dict(schema='neox-exact-real-v1',hidden_size=c.hidden_size,num_attention_heads=c.num_attention_heads,num_hidden_layers=c.num_hidden_layers,intermediate_size=c.intermediate_size,vocab_size=c.vocab_size,rotary_pct=c.rotary_pct,rotary_emb_base=c.rotary_emb_base,max_position_embeddings=c.max_position_embeddings,hidden_act=c.hidden_act,parallel=c.use_parallel_residual,rope_scaling=getattr(c,'rope_scaling',None),norm_eps=[(b.input_layernorm.eps,b.post_attention_layernorm.eps) for b in model.gpt_neox.layers],final_eps=model.gpt_neox.final_layer_norm.eps)
    h=hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    for name,p in model.named_parameters():
        h.update(name.encode()+b'\0');h.update(str(tuple(p.shape)).encode()+b'\0');h.update(str(p.dtype).encode()+b'\0');h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

def run_certified_neox(model,ids,library,*,budget=F(1,10000),bits=32,cached=False):
    """Return only admitted, immutable logits for a bounded fixed sequence.

    This certifies the recorded numerical result against the original real
    reference, including weight quantization if bits=16. The binary hash
    records file provenance, not a proof of executed machine instructions.
    """
    import copy,hashlib
    from pathlib import Path
    import numpy as np
    from .native_neox import NativeNeoX
    from .native_receipt import check_output
    if type(budget) not in (int,F) or budget<0 or type(bits) is not int or bits not in (16,32) or type(cached) is not bool:raise ValueError('receipt policy')
    # Check the bounded architecture before taking a private snapshot.
    c=model.config
    if not 4<=c.hidden_size<=8 or not 1<=c.num_hidden_layers<=2 or not 2<=c.vocab_size<=32 or not c.hidden_size<=c.intermediate_size<=16:raise ValueError('bounded receipt model')
    snapshot=copy.deepcopy(model)
    intervals=certify_neox_sequence(snapshot,ids)
    source=_neox_digest(snapshot);path=Path(library)
    binary=hashlib.sha256(path.read_bytes()).hexdigest()
    op=NativeNeoX(snapshot,library,bits=bits,capacity=len(ids))
    try:
        if cached:out=np.concatenate([op.run(np.array([k],np.int64)) for k in ids],axis=0)
        else:out=op.run(np.array(ids,np.int64))
    finally:op.close()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=binary:raise RuntimeError('library file changed')
    r=check_output(intervals,out,budget)
    if not r['admitted']:raise ArithmeticError('native NeoX output exceeds certified error budget')
    result=dict(**r,model_sha256=source,library_sha256=binary,output_sha256=hashlib.sha256(out.tobytes()).hexdigest(),tokens=ids,budget=F(budget),bits=bits,cached=cached,scope='recorded bounded NeoX output versus exact-real model')
    return result,np.frombuffer(out.tobytes(),dtype=out.dtype).reshape(out.shape)

def verify_neox_receipt(model,ids,output,receipt,*,max_budget=F(1,10000)):
    """Independently replay numerical admission; no trust in claimed error."""
    import hashlib
    from .native_receipt import check_output
    if type(receipt) is not dict or type(max_budget) not in (int,F) or max_budget<0:return False
    try:
        intervals=certify_neox_sequence(model,ids)
        if receipt['tokens']!=ids or receipt['model_sha256']!=_neox_digest(model) or receipt['output_sha256']!=hashlib.sha256(output.tobytes()).hexdigest() or type(receipt['budget']) is not F or not 0<=receipt['budget']<=max_budget:return False
        actual=check_output(intervals,output,receipt['budget'])
        return actual['admitted'] and all(receipt[k]==v for k,v in actual.items())
    except (AttributeError,KeyError,ValueError,TypeError,OverflowError):return False
