import torch,torch.distributed as dist
from axiom_gtc.hierarchical_training import bucket_gradient_mean
if __name__=='__main__':
    dist.init_process_group('gloo');rank=dist.get_rank();n=rank+1
    try:
        a=torch.tensor([[n*n,n]],dtype=torch.float64);b=torch.tensor([n,2*n,0.],dtype=torch.float64)
        x,y=bucket_gradient_mean((a,b),n);torch.testing.assert_close(x,torch.tensor([[5/3,1.]],dtype=torch.float64));torch.testing.assert_close(y,torch.tensor([1.,2.,0.],dtype=torch.float64))
        try:bucket_gradient_mean((a.flatten() if rank==0 else a,b),n)
        except ValueError:pass
        else:raise AssertionError('shape rejection missing')
        if rank==0:print('bucketed Gloo two-rank exact shape and gradient test PASS',flush=True)
    finally:dist.destroy_process_group()
