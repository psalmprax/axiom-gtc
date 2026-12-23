import torch,torch.distributed as dist
from axiom_gtc.factor_collective import factor_mean
dist.init_process_group('gloo')
try:
    rank=dist.get_rank();basis=torch.eye(16,dtype=torch.float64)[:3]
    x=torch.zeros((8,16),dtype=torch.float64);x[:,:3]=rank+1
    y,r=factor_mean(x,basis,rank+1)
    ref=x.clone();dist.all_reduce(ref);ref/=sum(i+1 for i in range(dist.get_world_size()))
    torch.testing.assert_close(y,ref);assert r['coordinate_payload_bytes']<r['dense_payload_bytes']
    print(r,flush=True)
finally:dist.destroy_process_group()
