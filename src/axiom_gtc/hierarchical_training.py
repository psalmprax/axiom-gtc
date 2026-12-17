"""Opt-in structured trainable parameters and bucketed distributed gradients."""
def kron_linear(x,a,b):
    """Trainable Kronecker factors; does not tie independently trained weights."""
    import torch
    if not all(isinstance(t,torch.Tensor) for t in (x,a,b)) or a.ndim!=2 or b.ndim!=2 or x.ndim<2 or x.shape[-1]!=a.shape[1]*b.shape[1] or x.device!=a.device or a.device!=b.device or x.dtype!=a.dtype or a.dtype!=b.dtype:raise ValueError('incompatible factors')
    t=x.reshape(-1,a.shape[1],b.shape[1])@b.T
    return (a@t).reshape(*x.shape[:-1],a.shape[0]*b.shape[0])

def bucket_gradient_mean(gradients,examples,group=None):
    """One coalesced FP64 gradient bucket, same ordered shapes on all ranks."""
    import torch,torch.distributed as dist,hashlib
    from .hybrid_ops import weighted_gradient_mean
    if not dist.is_initialized():raise ValueError('initialize group first')
    device=torch.device('cuda',torch.cuda.current_device()) if dist.get_backend(group)=='nccl' else torch.device('cpu')
    valid=type(gradients) in (tuple,list) and 0<len(gradients)<=1024 and all(isinstance(g,torch.Tensor) and g.dtype==torch.float64 and g.device==device and g.numel()>0 for g in gradients) and sum(g.numel() for g in gradients)<=10000000 and type(examples) is int and 0<examples<=1000000000
    sig=hashlib.sha256(repr([tuple(g.shape) for g in gradients]).encode()).digest() if valid else bytes(32)
    meta=torch.tensor([int(valid),*sig],device=device,dtype=torch.int64);allmeta=[torch.empty_like(meta) for _ in range(dist.get_world_size(group))];dist.all_gather(allmeta,meta,group=group)
    if not all(torch.equal(t,meta) for t in allmeta) or not valid:raise ValueError('collective bucket mismatch')
    y=weighted_gradient_mean(torch.cat([g.detach().reshape(-1) for g in gradients]),examples,group=group)
    return tuple(t.reshape(g.shape) for t,g in zip(y.split([g.numel() for g in gradients]),gradients))
