"""Opt-in zero-padding of compressed QK head features to the original V width.

This changes only transient execution layout, never the learned factors or
scores. Equal-width SDPA may use a faster kernel than mismatched QK/V widths.
"""
import math
from torch import nn
from torch.nn import functional as F
from .geometric_transformer_compression import GeometricQKAttention

class PaddedGeometricQKAttention(GeometricQKAttention):
    def __init__(self,source):
        if not isinstance(source,GeometricQKAttention):raise ValueError('geometry attention required')
        nn.Module.__init__(self)
        self.d=source.d;self.heads=source.heads;self.head_rank=source.head_rank;self.value_dim=source.value_dim
        self.q=source.q;self.k=source.k;self.value=source.value;self.out=source.out

    def forward(self,x):
        B,T,D=x.shape
        q=self.q(x).reshape(B,T,self.heads,self.head_rank).transpose(1,2)
        k=self.k(x).reshape(B,T,self.heads,self.head_rank).transpose(1,2)
        v=self.value(x).reshape(B,T,self.heads,self.value_dim).transpose(1,2)
        pad=self.value_dim-self.head_rank
        if pad:
            q=F.pad(q,(0,pad));k=F.pad(k,(0,pad))
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.,scale=1/math.sqrt(self.value_dim))
        return self.out(y.transpose(1,2).reshape(B,T,D))


def enable_padded_geometry(model):
    """Replace only actual compressed attention blocks; state_dict unchanged."""
    count=0
    for name in ('block1','block2'):
        block=getattr(model,name);a=block.attn
        if isinstance(a,PaddedGeometricQKAttention):continue
        if isinstance(a,GeometricQKAttention):block.attn=PaddedGeometricQKAttention(a);count+=1
    if not count:raise ValueError('no geometric QK attention blocks')
    return model
