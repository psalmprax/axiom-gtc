"""Complete real-arithmetic bound for two bounded CompressedLM instances.

Uniform infinity error for every unpadded sequence within shared position
capacity, assuming the exact real definitions of LayerNorm, softmax, GELU
and matrix operations. The two networks must have identical topology.
No IEEE rounding or native fused projection approximation is covered.
"""
from fractions import Fraction as F
import math
from .error_graph import BoundNode,certify_graph
def certify_latent_model(reference,approximation):
    import torch
    from .compressed_lm import CompressedLM
    a,b=reference,approximation
    if type(a) is not CompressedLM or type(b) is not CompressedLM or a.training or b.training or any(t.device.type!='cpu' or t.dtype!=torch.float32 or not torch.isfinite(t).all().item() for m in (a,b) for t in m.parameters()):raise ValueError('frozen CPU FP32 architectures required')
    d=a.latent_width;v=a.embedding.num_embeddings
    if not 2<=d<=32 or not 2<=v<=128 or not 1<=len(a.blocks)<=4 or a.max_tokens>128 or a.max_tokens!=b.max_tokens or a.latent_width!=b.latent_width or a.embedding.weight.shape!=b.embedding.weight.shape or a.position.weight.shape!=b.position.weight.shape or len(a.blocks)!=len(b.blocks):raise ValueError('bounded same topology')
    def vector(t):return tuple(F(float(x)) for x in t.detach().reshape(-1).tolist())
    def matrix(t):return tuple(tuple(F(float(x)) for x in row) for row in t.detach().tolist())
    def magnitude(x):return max(map(abs,vector(x)))
    def diff(x,y):return max(abs(i-j) for i,j in zip(vector(x),vector(y)))
    def root_lower(x):
        x=F(x);s=1<<40;k=math.isqrt(x.numerator*s*s//x.denominator)
        if not k:raise ValueError('epsilon too small')
        return F(k,s)
    nodes=[]
    def add(op,i,other=None,ref=None,ap=None):
        nodes.append(BoundNode(op,i,b=other,reference=ref,approximation=ap));return len(nodes)
    def linear(i,x,y,*,transpose=False):
        if x.weight.shape!=y.weight.shape or (x.bias is None)!=(y.bias is None):raise ValueError('linear topology')
        w=matrix(x.weight.T if transpose else x.weight);z=matrix(y.weight.T if transpose else y.weight)
        if x.bias is None:return add('linear',i,ref=w,ap=z)
        if transpose:raise ValueError('transpose bias')
        return add('affine',i,ref=(w,vector(x.bias)),ap=(z,vector(y.bias)))
    def norm(i,x,y):
        if x.eps!=y.eps or x.weight.shape!=y.weight.shape:raise ValueError('normalization topology')
        eps=F(x.eps)
        return add('layernorm',i,ref=(vector(x.weight),vector(x.bias),eps,root_lower(eps)),ap=(vector(y.weight),vector(y.bias)))
    i=0
    for x,y in zip(a.blocks,b.blocks):
        h=norm(i,x.norm1,y.norm1);p,q=x.attention,y.attention
        if p.rank!=q.rank:raise ValueError('attention topology')
        query=linear(h,p.query,q.query);query=linear(query,p.key_out,q.key_out,transpose=True)
        key=linear(h,p.key,q.key);value=linear(h,p.value,q.value)
        z=add('attention',query,other=(key,value),ref=1/root_lower(d))
        z=linear(z,p.value_out,q.value_out);z=linear(z,p.out,q.out)
        i=add('add',i,z)
        h=norm(i,x.norm2,y.norm2)
        h=linear(h,x.up.down,y.up.down);h=linear(h,x.up.up,y.up.up);h=add('gelu',h)
        h=linear(h,x.down.down,y.down.down);h=linear(h,x.down.up,y.down.up)
        i=add('add',i,h)
    i=norm(i,a.norm,b.norm)
    i=add('linear',i,ref=matrix(a.embedding.weight),ap=matrix(b.embedding.weight))
    radius=magnitude(a.embedding.weight)+magnitude(a.position.weight)
    error=diff(a.embedding.weight,b.embedding.weight)+diff(a.position.weight,b.position.weight)
    bounds=certify_graph(d,radius,error,tuple(nodes),dyadic_bits=48)
    return bounds[i],{'nodes':len(nodes),'scope':'complete bounded CompressedLM real arithmetic, all positions; no IEEE rounding','input_error':error,'dyadic_outward_bits':48}
