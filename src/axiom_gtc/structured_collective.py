"""Opt-in structured training and exact common-support collective."""
def common_support_mean(local_sum,indices,examples,group=None):
    import torch,torch.distributed as dist,hashlib
    from .hybrid_ops import weighted_gradient_mean
    if not dist.is_initialized():raise ValueError('initialize distributed group')
    device=torch.device('cuda',torch.cuda.current_device()) if dist.get_backend(group)=='nccl' else torch.device('cpu')
    valid=isinstance(local_sum,torch.Tensor) and local_sum.device==device and local_sum.dtype==torch.float64 and local_sum.ndim==1 and 0<local_sum.numel()<=10000000 and isinstance(indices,torch.Tensor) and indices.device==device and indices.dtype==torch.int64 and indices.ndim==1 and 0<indices.numel()<=local_sum.numel() and type(examples) is int and 0<examples<=1000000000
    if valid:
        valid=bool(indices.min()>=0 and indices.max()<local_sum.numel() and (indices[1:]>indices[:-1]).all() and torch.isfinite(local_sum).all())
    if valid:
        mask=torch.ones(local_sum.numel(),dtype=torch.bool,device=device);mask[indices]=False
        valid=not bool((local_sum[mask]!=0).any())
    sig=hashlib.sha256(indices.cpu().contiguous().numpy().tobytes()).digest() if valid else bytes(32)
    meta=torch.tensor([int(valid),local_sum.numel() if valid else 0,*sig],dtype=torch.int64,device=device)
    peers=[torch.empty_like(meta) for _ in range(dist.get_world_size(group))];dist.all_gather(peers,meta,group=group)
    if not valid or not all(torch.equal(x,meta) for x in peers):raise ValueError('common support rejected')
    y=weighted_gradient_mean(local_sum[indices],examples,group=group)
    out=torch.zeros_like(local_sum);out[indices]=y
    return out,{'dense_data_bytes':local_sum.numel()*8,'sparse_data_bytes':y.numel()*8,'metadata_bytes_per_rank':meta.numel()*8}
