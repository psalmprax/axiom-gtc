"""Inference-only exact-key grouping for noncausal attention."""
class PreparedAttention:
    def __init__(self,k,v):
        import torch
        if not isinstance(k,torch.Tensor) or not isinstance(v,torch.Tensor) or k.ndim!=4 or v.ndim!=4 or k.shape[:3]!=v.shape[:3] or min(*k.shape,*v.shape)<=0 or k.dtype!=v.dtype or k.device!=v.device or k.dtype not in (torch.float32,torch.float64) or k.requires_grad or v.requires_grad or max(k.numel(),v.numel())>10000000:raise ValueError('require bounded detached floating key/value tensors')
        if not torch.isfinite(k).all().item() or not torch.isfinite(v).all().item():raise ValueError('nonfinite attention values')
        self._shape=tuple(k.shape);self._dv=v.shape[-1];self._dtype=k.dtype;self._device=k.device
        groups=[]
        for b in range(k.shape[0]):
            for h in range(k.shape[1]):
                keys,ids,counts=torch.unique(k[b,h],dim=0,return_inverse=True,return_counts=True)
                if keys.shape[0]<k.shape[2]:
                    sums=torch.zeros((keys.shape[0],v.shape[-1]),device=v.device,dtype=torch.float64)
                    sums.index_add_(0,ids,v[b,h].double())
                    means=(sums/counts[:,None]).to(v.dtype);bias=counts.double().log().to(k.dtype)
                    if not torch.isfinite(means).all().item():raise ValueError('attention group mean overflow')
                    groups.append((keys.contiguous(),means.contiguous(),bias))
                else:groups.append((k[b,h].detach().clone(),v[b,h].detach().clone(),None))
        self._groups=tuple(groups)
    @property
    def unique_counts(self):return tuple(k.shape[0] for k,v,bias in self._groups)
    def apply(self,q):
        import torch
        if not isinstance(q,torch.Tensor) or q.ndim!=4 or tuple(q.shape[:2])!=self._shape[:2] or q.shape[-1]!=self._shape[-1] or q.dtype!=self._dtype or q.device!=self._device or q.requires_grad or not q.shape[-2] or q.numel()>10000000 or q.shape[0]*q.shape[1]*q.shape[-2]*self._dv>10000000:raise ValueError('invalid prepared attention query')
        if not torch.isfinite(q).all().item():raise ValueError('nonfinite query')
        out=[]
        for i,(k,v,bias) in enumerate(self._groups):
            b,h=divmod(i,self._shape[1]);x=q[b,h][None,None]
            out.append(torch.nn.functional.scaled_dot_product_attention(x,k[None,None],v[None,None],attn_mask=None if bias is None else bias[None,:])[0,0])
        return torch.stack(out).reshape(*q.shape[:3],self._dv)
