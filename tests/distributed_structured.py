import torch,torch.distributed as dist
from axiom_gtc.structured_collective import common_support_mean
if __name__=='__main__':
    dist.init_process_group('gloo')
    try:
        rank=dist.get_rank();x=torch.zeros(4096,dtype=torch.float64);ids=torch.tensor([0,5,100],dtype=torch.int64);x[ids]=rank+1
        y,info=common_support_mean(x,ids,rank+1)
        torch.testing.assert_close(y[ids],torch.ones(3,dtype=torch.float64));assert y.count_nonzero()==3
        assert info['sparse_data_bytes']==24
        if rank==0:x[9]=1
        try:common_support_mean(x,ids,rank+1)
        except ValueError:pass
        else:raise AssertionError('missing rejection')
        if rank==0:print(info,flush=True)
    finally:dist.destroy_process_group()
