"""Distributed factor-coordinate reduction with an explicit shared basis."""
def factor_mean(local_sum,basis,examples,group=None):
    """Reduce only coordinates; return dense reconstruction and error receipt.
    Basis must be identical and near orthonormal. Residual is measured, not
    a rigorous floating-point bound. All ranks participate in preflight.
    """
    import torch,torch.distributed as dist,hashlib
    from .hybrid_ops import weighted_gradient_mean
    if not dist.is_initialized():raise ValueError('initialize group first')
    dev=torch.device('cuda',torch.cuda.current_device()) if dist.get_backend(group)=='nccl' else torch.device('cpu')
    ok=isinstance(local_sum,torch.Tensor) and isinstance(basis,torch.Tensor) and local_sum.device==basis.device==dev and local_sum.dtype==basis.dtype==torch.float64 and local_sum.ndim==2 and basis.ndim==2 and 1<=basis.shape[0]<=min(128,basis.shape[1]) and local_sum.shape[1]==basis.shape[1] and 0<local_sum.numel()<=10000000 and basis.numel()<=1000000 and type(examples) is int and 0<examples<=1000000000
    if ok:
        ok=bool(torch.isfinite(local_sum).all() and torch.isfinite(basis).all() and torch.allclose(basis@basis.T,torch.eye(len(basis),device=dev,dtype=torch.float64),atol=1e-10,rtol=1e-10))
    sig=hashlib.sha256(basis.detach().cpu().contiguous().numpy().tobytes()).digest() if ok else bytes(32)
    meta=torch.tensor([int(ok),*(local_sum.shape if ok else (0,0)),len(basis) if ok else 0,*sig],dtype=torch.int64,device=dev)
    peers=[torch.empty_like(meta) for _ in range(dist.get_world_size(group))];dist.all_gather(peers,meta,group=group)
    if not ok or not all(torch.equal(z,meta) for z in peers):raise ValueError('factor collective contract')
    z=local_sum@basis.T;res=(local_sum-z@basis).norm()
    residual=weighted_gradient_mean(res.reshape(1),examples,group=group)
    avg=weighted_gradient_mean(z.reshape(-1),examples,group=group).reshape(z.shape)
    return avg@basis,dict(dense_payload_bytes=local_sum.numel()*8,coordinate_payload_bytes=z.numel()*8,metadata_bytes_per_rank=meta.numel()*8,residual_payload_bytes=8,mean_residual_upper_estimate=float(residual.item()),floating_point_certified=False)
