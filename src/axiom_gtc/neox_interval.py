"""Bounded exact-real GPT-NeoX interval oracle, independent of native code.

Only rotary dimension 2 (unit frequency), fixed short sequence, tiny frozen
FP32 model. Recorded-output bounds do not prove compiler or future runs.
"""
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
from .interval_transformer import Interval,outward,isum,gelu,softmax,layernorm

@lru_cache(maxsize=4)
def unit_rope(t):
    if type(t) is not int or not 0<=t<=3:raise ValueError('rotary position domain')
    x=F(t);n=24
    c=sum(((-1)**k*x**(2*k)/factorial(2*k) for k in range(n+1)),F(0))
    s=sum(((-1)**k*x**(2*k+1)/factorial(2*k+1) for k in range(n+1)),F(0))
    # Taylor remainder: derivatives of sin/cos are bounded by one.
    rc=x**(2*n+2)/factorial(2*n+2);rs=x**(2*n+3)/factorial(2*n+3)
    return outward(c-rc,c+rc),outward(s-rs,s+rs)

def certify_neox_sequence(model,ids):
    import torch
    from transformers import GPTNeoXForCausalLM
    if type(model) is not GPTNeoXForCausalLM or model.training or any(p.requires_grad or p.dtype!=torch.float32 or p.device.type!='cpu' or not torch.isfinite(p).all().item() for p in model.parameters()):raise ValueError('frozen CPU FP32 NeoX')
    c=model.config;d=c.hidden_size;h=c.num_attention_heads;vocab=c.vocab_size
    if not 4<=d<=8 or not 1<=h<=d or d%h or int(d//h*c.rotary_pct)!=2 or c.hidden_act!='gelu' or getattr(c,'rope_scaling',None) is not None or not 1<=c.num_hidden_layers<=2 or not d<=c.intermediate_size<=16 or not 2<=vocab<=32 or type(ids) is not tuple or not 1<=len(ids)<=min(4,c.max_position_embeddings) or any(type(i) is not int or not 0<=i<vocab for i in ids):raise ValueError('bounded NeoX domain')
    hd=d//h;scale=Interval.point(1)/Interval.point(hd).sqrt()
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
        a,b=unit_rope(t)
        return (x[0]*a-x[1]*b,x[1]*a+x[0]*b)+x[2:]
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
    return dict(**check_output(intervals,output,budget),scope='observed bounded NeoX output versus exact-real rational interval, rotary dimension 2 only')
