"""Trainable latent-key/value attention: no dense K/V materialization.

This is an experimental architecture, not a drop-in exact transformation of
arbitrary pretrained attention. The dense oracle uses the same factors.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class LowRankLinear(nn.Module):
    def __init__(self,n,o,rank,bias=True):
        super().__init__()
        if any(type(x) is not int for x in (n,o,rank)) or not 1<=rank<=min(n,o) or max(n,o)>8192:raise ValueError('rank domain')
        self.down=nn.Linear(n,rank,bias=False);self.up=nn.Linear(rank,o,bias=bias)
    def forward(self,x):return self.up(self.down(x))

class LatentAttention(nn.Module):
    def __init__(self,width,rank):
        super().__init__()
        if type(width) is not int or type(rank) is not int or not 1<=rank<=width<=4096:raise ValueError('attention rank')
        self.width=width;self.rank=rank
        self.query=nn.Linear(width,width,bias=False);self.key=nn.Linear(width,rank,bias=False);self.value=nn.Linear(width,rank,bias=False)
        self.key_out=nn.Linear(rank,width,bias=False);self.value_out=nn.Linear(rank,width,bias=False);self.out=nn.Linear(width,width,bias=False)
    def _query(self,x):return self.query(x)@self.key_out.weight
    def _attention(self,q,k,v,causal):
        return F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=causal,scale=1/math.sqrt(self.width))[:,0]
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.width or not 1<=x.shape[1]<=4096:raise ValueError('attention input')
        z=self._attention(self._query(x),self.key(x),self.value(x),True)
        return self.out(self.value_out(z))
    def dense_oracle(self,x):
        q=self.query(x);k=self.key_out(self.key(x));v=self.value_out(self.value(x))
        z=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True,scale=1/math.sqrt(self.width))[:,0]
        return self.out(z)
    def cache(self,batch,max_tokens):
        if self.training or type(batch) is not int or type(max_tokens) is not int or not 1<=batch<=64 or not 1<=max_tokens<=16384 or batch*max_tokens*self.rank>10000000:raise ValueError('cache budget or training mode')
        return LatentCache(self,batch,max_tokens)

class LatentCache:
    def __init__(self,layer,batch,capacity):
        p=next(layer.parameters());self.layer=layer;self.size=0;self.capacity=capacity;self.batch=batch
        self._versions=tuple((id(t),t._version) for t in layer.parameters())
        self.keys=torch.empty(batch,capacity,layer.rank,device=p.device,dtype=p.dtype);self.values=torch.empty_like(self.keys)
    @property
    def allocated_bytes(self):return (self.keys.numel()+self.values.numel())*self.keys.element_size()
    def step(self,x):
        a=self.layer
        if a.training or torch.is_grad_enabled() or tuple((id(t),t._version) for t in a.parameters())!=self._versions or x.shape!=(self.batch,1,a.width) or x.device!=self.keys.device or x.dtype!=self.keys.dtype or self.size>=self.capacity:raise ValueError('invalid or stale latent cache')
        j=self.size;self.keys[:,j:j+1].copy_(a.key(x));self.values[:,j:j+1].copy_(a.value(x))
        y=a.out(a.value_out(a._attention(a._query(x),self.keys[:,:j+1],self.values[:,:j+1],False)))
        self.size+=1
        return y

class LatentBlock(nn.Module):
    def __init__(self,width,kv_rank,mlp_rank):
        super().__init__()
        self.norm1=nn.LayerNorm(width);self.attention=LatentAttention(width,kv_rank)
        self.norm2=nn.LayerNorm(width);self.up=LowRankLinear(width,4*width,mlp_rank);self.down=LowRankLinear(4*width,width,mlp_rank)
    def forward(self,x):
        x=x+self.attention(self.norm1(x))
        return x+self.down(F.gelu(self.up(self.norm2(x))))
