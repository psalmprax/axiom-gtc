"""End-to-end interval replay of a small latent transformer.

Encloses exact-real execution and a *specified* sequential binary32
algorithm on fixed token sequences. All arithmetic and transcendental
enclosures use rational bounds. This does not certify external BLAS,
native SIMD reassociation, platform libm, or arbitrary pretrained models.
"""
from fractions import Fraction as F
from .interval_transformer import Interval,exp_negative,erf,isum
def certify_sequence(model,ids,*,binary32=False):
    import torch
    from .compressed_lm import CompressedLM
    if type(model) is not CompressedLM or model.training or any(t.requires_grad or t.dtype!=torch.float32 or t.device.type!='cpu' or not torch.isfinite(t).all().item() for t in model.parameters()):raise ValueError('frozen CPU FP32 model')
    d=model.latent_width;v=model.embedding.num_embeddings
    if type(ids) is not tuple or not 1<=len(ids)<=min(4,model.max_tokens) or any(type(i) is not int or not 0<=i<v for i in ids) or not 2<=d<=8 or not 2<=v<=32 or not 1<=len(model.blocks)<=2 or type(binary32) is not bool:raise ValueError('bounded sequence domain')
    def point(v):return Interval.point(F(float(v)))
    def r(a):return a.binary32() if binary32 else a
    def add(a,b):return r(a+b)
    def sub(a,b):return r(a-b)
    def mul(a,b):return r(a*b)
    def div(a,b):return r(a/b)
    def sqrt(a):return r(Interval(max(F(0),a.lo),a.hi).sqrt())
    def total(xs):
        a=point(0)
        for x in xs:a=add(a,x)
        return a
    def vec(t):return tuple(point(v) for v in t.detach().tolist())
    def linear(rows,mod,transpose=False):
        w=mod.weight.T if transpose else mod.weight
        w=tuple(vec(q) for q in w);bias=None if mod.bias is None else vec(mod.bias)
        if transpose and bias is not None:raise ValueError('transpose bias')
        def row(x):
            z=tuple(total(mul(a,b) for a,b in zip(x,y)) for y in w)
            return z if bias is None else tuple(add(a,b) for a,b in zip(z,bias))
        return tuple(row(x) for x in rows)
    def ln(rows,mod):
        g,b=vec(mod.weight),vec(mod.bias);eps=point(mod.eps);width=point(d);out=[]
        for x in rows:
            mean=div(total(x),width);c=tuple(sub(z,mean) for z in x)
            # square interval is nonnegative even when endpoints straddle zero
            var=div(total(r(z.square()) for z in c),width)
            den=sqrt(add(var,eps))
            out.append(tuple(add(mul(div(z,den),a),b0) for z,a,b0 in zip(c,g,b)))
        return tuple(out)
    def exp_interval(a):
        def at(z):
            e=exp_negative(abs(z))
            return e if z<=0 else Interval.point(1)/e
        return r(Interval(at(a.lo).lo,at(a.hi).hi))
    def softmax(x):
        mx=Interval(max(v.lo for v in x),max(v.hi for v in x))
        e=tuple(exp_interval(sub(v,mx)) for v in x);den=total(e)
        if den.lo<=0:raise ValueError('unresolved softmax denominator')
        return tuple(div(v,den) for v in e)
    def gelu(a):
        z=div(a,sqrt(point(2)));p=r(erf(z))
        return mul(mul(a,point(.5)),add(point(1),p))
    def plus(x,y):return tuple(tuple(add(a,b) for a,b in zip(p,q)) for p,q in zip(x,y))
    x=plus(tuple(vec(model.embedding.weight[i]) for i in ids),tuple(vec(model.position.weight[i]) for i in range(len(ids))))
    for b in model.blocks:
        a=b.attention;h=ln(x,b.norm1);q=linear(linear(h,a.query),a.key_out,True);k=linear(h,a.key);v0=linear(h,a.value)
        scale=div(point(1),sqrt(point(d)));att=[]
        for t,row in enumerate(q):
            scores=tuple(mul(total(mul(i,j) for i,j in zip(row,key)),scale) for key in k[:t+1]);p=softmax(scores)
            att.append(tuple(total(mul(p[j],v0[j][i]) for j in range(t+1)) for i in range(a.rank)))
        x=plus(x,linear(linear(tuple(att),a.value_out),a.out))
        h=linear(linear(ln(x,b.norm2),b.up.down),b.up.up);h=tuple(tuple(gelu(z) for z in row) for row in h)
        x=plus(x,linear(linear(h,b.down.down),b.down.up))
    w=tuple(vec(q) for q in model.embedding.weight)
    logits=tuple(tuple(total(mul(a,b) for a,b in zip(x,q)) for q in w) for x in ln(x,model.norm))
    winners=[]
    for row in logits:
        i=max(range(len(row)),key=lambda i:row[i].lo)
        winners.append(i if all(row[i].lo>z.hi for j,z in enumerate(row) if i!=j) else None)
    return logits,dict(scope='fixed sequence sequential binary32 reference' if binary32 else 'fixed sequence exact real reference',tokens=len(ids),certified_argmax=tuple(winners),max_interval_width=max(z.hi-z.lo for row in logits for z in row))
def sequence_roundoff(model,ids):
    real,_=certify_sequence(model,ids);fp,receipt=certify_sequence(model,ids,binary32=True)
    err=max(max(abs(a.lo-b.hi),abs(a.hi-b.lo)) for row,s in zip(real,fp) for a,b in zip(row,s))
    return dict(**receipt,roundoff_upper_bound=err)
