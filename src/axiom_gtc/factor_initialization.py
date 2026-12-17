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
        right=s[:rank,None].sqrt()*v[:rank]
        if isinstance(scale,tuple):
            v0,inv,base=scale;right=right/base+((right@v0.T)*inv)@v0
        elif scale.ndim==2:right=torch.linalg.solve_triangular(scale.T,right.T,upper=True).T
        else:right=right/scale
        z.down.weight.copy_(right)
        if orig.bias is not None:z.up.bias.copy_(orig.bias)
    if z.up.bias is not None:z.up.bias.requires_grad_(False)
    return z

def covariance_basis(weight,gram):
    """Whiten the regularized activation Gram objective, bounded CPU FP64.

    For G=L L^T, truncated SVD(W L) minimizes weighted squared error.
    Returned transform is inverted by a triangular solve, not explicit inverse.
    This is calibration fitting, not a held-out quality guarantee.
    """
    if type(weight) is not torch.Tensor or weight.ndim!=2 or weight.dtype!=torch.float32 or weight.device.type!='cpu' or not torch.isfinite(weight).all() or not 1<=weight.shape[1]<=512:raise ValueError('covariance weight domain')
    n=weight.shape[1]
    if type(gram) is not torch.Tensor or gram.shape!=(n,n) or gram.device.type!='cpu' or not torch.isfinite(gram).all():raise ValueError('covariance domain')
    with torch.no_grad():
        g=gram.double();g=(g+g.T)*.5
        ridge=max(float(g.diagonal().mean())*.01,1e-8)
        l=torch.linalg.cholesky(g+ridge*torch.eye(n,dtype=torch.float64))
        u,s,v=torch.linalg.svd(weight.double()@l,full_matrices=False)
    return u,s,v,l

def sampled_covariance_basis(weight,activations):
    """Thin-SVD regularized Gram square root without n-by-n allocation.

    X=U S V^T, G=X^T X/k + ridge I. Apply G^(+/-1/2)
    as a scalar identity plus a correction in the sampled row space.
    """
    if type(weight) is not torch.Tensor or weight.ndim!=2 or weight.dtype!=torch.float32 or weight.device.type!='cpu' or not torch.isfinite(weight).all() or not 1<=weight.shape[1]<=4096 or weight.numel()>8388608:raise ValueError('sampled weight domain')
    if type(activations) is not torch.Tensor or activations.ndim!=2 or not 2<=len(activations)<=256 or activations.shape[1]!=weight.shape[1] or activations.device.type!='cpu' or not torch.isfinite(activations).all():raise ValueError('sampled activation domain')
    with torch.no_grad():
        x=activations.detach().double()
        _,s,v=torch.linalg.svd(x,full_matrices=False)
        ridge=max(float(x.square().mean())*.01,1e-8)
        base=ridge**.5
        a=(s.square()/len(x)+ridge).sqrt()
        w=weight.double()
        transformed=w*base+((w@v.T)*(a-base))@v
        u,s1,v1=torch.linalg.svd(transformed,full_matrices=False)
        return u,s1,v1,(v,1/a-1/base,base)
