"""Research-only packed groupwise linear weights with optional orthogonal basis.

The signed dyadic Walsh-Hadamard basis is exactly invertible in real arithmetic;
quantization is approximate. No persistent dequantized weight cache is kept.
"""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _fwht_block(x):
    n=x.shape[-1]
    if n==1:return x
    h=1
    while h<n:
        v=x.reshape(*x.shape[:-1],n//(2*h),2,h)
        a,b=v[...,0,:],v[...,1,:]
        x=torch.stack((a+b,a-b),dim=-2).reshape(*x.shape[:-1],n);h*=2
    return x/math.sqrt(n)

def dyadic_hadamard(x):
    """Orthogonal block diagonal H, including non-power-of-two input width."""
    n=x.shape[-1];parts=[];start=0
    while start<n:
        w=1<<((n-start).bit_length()-1)
        parts.append(_fwht_block(x[...,start:start+w]));start+=w
    return torch.cat(parts,dim=-1)

def _signs(n,seed,device,dtype):
    a=np.random.default_rng(seed).choice(np.array([-1,1],np.int8),size=n)
    return torch.from_numpy(a).to(device=device,dtype=dtype)

def basis_transform(x,signs):return dyadic_hadamard(x*signs)
def inverse_basis_transform(x,signs):return dyadic_hadamard(x)*signs


class GeometricPackedLinear(nn.Module):
    """Exact byte-packed 2/4/8-bit symmetric groupwise weights, FP32 scales.

    The forward path explicitly unpacks on demand; this is a storage/quality
    experiment, not a fused integer GEMM or guaranteed latency improvement.
    """
    def __init__(self,linear,bits=4,group_size=16,rotation=False,seed=0):
        super().__init__()
        if not isinstance(linear,nn.Linear) or type(bits) is not int or bits not in (2,4,8) or type(group_size) is not int or not 1<=group_size<=128 or type(rotation) is not bool or type(seed) is not int or seed<0:
            raise ValueError("packed linear options")
        w=linear.weight.detach().float().cpu()
        if not torch.isfinite(w).all():raise ValueError("nonfinite weights")
        self.in_features=linear.in_features;self.out_features=linear.out_features
        self.bits=bits;self.group_size=group_size;self.rotation=rotation;self.seed=seed
        signs=_signs(self.in_features,seed,w.device,w.dtype)
        self.register_buffer("signs",signs,persistent=False)
        if rotation:w=basis_transform(w,signs)
        ng=(self.in_features+group_size-1)//group_size;qmax=(1<<(bits-1))-1
        values=[];scales=[]
        for j in range(ng):
            block=w[:,j*group_size:(j+1)*group_size]
            scale=block.abs().amax(dim=1)/qmax
            scale=torch.where(scale>0,scale,torch.ones_like(scale))
            q=torch.round(block/scale[:,None]).clamp(-qmax,qmax).to(torch.int16)+qmax
            values.append(q.to(torch.uint8));scales.append(scale)
        codes=torch.cat(values,dim=1).reshape(-1).numpy()
        per=8//bits;pad=(-len(codes))%per
        if pad:codes=np.pad(codes,(0,pad))
        packed=np.zeros(len(codes)//per,np.uint8)
        for k in range(per):packed|=(codes[k::per]<<np.uint8(k*bits))
        self.register_buffer("packed",torch.from_numpy(packed.copy()))
        self.register_buffer("scales",torch.stack(scales,dim=1).contiguous())
        self.register_buffer("bias",None if linear.bias is None else linear.bias.detach().float().cpu().clone())

    def unpack_basis(self):
        per=8//self.bits;qmax=(1<<(self.bits-1))-1
        values=torch.stack(tuple((self.packed>>(k*self.bits))&((1<<self.bits)-1) for k in range(per)),dim=-1).reshape(-1)[:self.out_features*self.in_features]
        if torch.any(values>2*qmax):raise ValueError("invalid packed weight code")
        q=values.to(self.scales.dtype).reshape(self.out_features,self.in_features)-qmax
        scales=self.scales.repeat_interleave(self.group_size,dim=1)[:,:self.in_features]
        return q*scales

    def materialized_weight(self):
        w=self.unpack_basis()
        return inverse_basis_transform(w,self.signs) if self.rotation else w

    def forward(self,x):
        if self.rotation:x=basis_transform(x,self.signs.to(dtype=x.dtype))
        return F.linear(x,self.unpack_basis().to(dtype=x.dtype),None if self.bias is None else self.bias.to(dtype=x.dtype))

    @property
    def stored_weight_bytes(self):
        return self.packed.numel()*self.packed.element_size()+self.scales.numel()*self.scales.element_size()


def selected_linears(model):
    return {name:m for name,m in model.named_modules() if isinstance(m,nn.Linear) and (name.startswith("block1.") or name.startswith("block2."))}

def _replace(model,name,new):
    parent,path=name.rsplit(".",1)
    setattr(model.get_submodule(parent),path,new)

def pack_model(model,config,*,materialized=False):
    """Config maps actual linear names to constructor options; no global default."""
    m=copy.deepcopy(model).eval()
    valid=selected_linears(m)
    if not set(config)<=set(valid):raise ValueError("unknown linear layer")
    for name,options in config.items():
        old=valid[name];new=GeometricPackedLinear(old,**options)
        if materialized:
            with torch.no_grad():old.weight.copy_(new.materialized_weight())
        else:_replace(m,name,new)
    return m

def payload_bytes(model):
    return sum(v.numel()*v.element_size() for v in model.state_dict().values())
