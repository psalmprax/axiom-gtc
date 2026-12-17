"""Activation-weighted factor initialization with strict parameter savings."""
import torch
from .latent_transformer import LowRankLinear

def candidate_ranks(n,o):
    if type(n) is not int or type(o) is not int or not 1<=min(n,o)<=max(n,o)<=8192:raise ValueError('factor dimensions')
    cap=(n*o-1)//(n+o)
    return tuple(sorted({max(1,cap*i//100) for i in (98,85,65,50) if cap>0},reverse=True))

def factor_basis(weight,activation_rms=None):
    if type(weight) is not torch.Tensor or weight.ndim!=2 or weight.dtype!=torch.float32 or weight.device.type!='cpu' or not torch.isfinite(weight).all():raise ValueError('weight domain')
    if activation_rms is None:scale=torch.ones(weight.shape[1],dtype=weight.dtype)
    else:
        if activation_rms.shape!=(weight.shape[1],) or not torch.isfinite(activation_rms).all() or (activation_rms<0).any():raise ValueError('calibration RMS')
        scale=activation_rms.detach().to(weight).clamp_min(max(float(activation_rms.max())*1e-3,1e-6))
    with torch.no_grad():u,s,v=torch.linalg.svd(weight.detach()*scale,full_matrices=False)
    return u,s,v,scale

def factor_from_basis(orig,rank,basis):
    u,s,v,scale=basis
    if type(rank) is not int or rank<1 or rank>min(orig.in_features,orig.out_features) or rank*(orig.in_features+orig.out_features)>=orig.weight.numel():raise ValueError('non-saving rank')
    z=LowRankLinear(orig.in_features,orig.out_features,rank,bias=orig.bias is not None)
    with torch.no_grad():
        z.up.weight.copy_(u[:,:rank]*s[:rank].sqrt())
        z.down.weight.copy_(s[:rank,None].sqrt()*(v[:rank]/scale))
        if orig.bias is not None:z.up.bias.copy_(orig.bias)
    if z.up.bias is not None:z.up.bias.requires_grad_(False)
    return z
