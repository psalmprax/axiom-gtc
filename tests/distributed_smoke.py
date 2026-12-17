import torch,torch.distributed as dist
from axiom_gtc.hybrid_ops import weighted_gradient_mean
if __name__=='__main__':
    dist.init_process_group('gloo');rank=dist.get_rank();n=rank+1
    try:
        x=torch.tensor([n*n,n,0.],dtype=torch.float64)
        y=weighted_gradient_mean(x,n);torch.testing.assert_close(y,torch.tensor([5/3,1.,0.],dtype=torch.float64))
        try:weighted_gradient_mean(x[:2] if rank==0 else x,n)
        except ValueError:pass
        else:raise AssertionError('shape rejection missing')
        model=torch.nn.Linear(2,1,bias=False,dtype=torch.float64);model.weight.data.fill_(.25)
        data=torch.arange(6,dtype=torch.float64).reshape(3,2)/4;target=torch.tensor([[.2],[.4],[.7]],dtype=torch.float64)
        idx=slice(0,1) if rank==0 else slice(1,3)
        loss=(model(data[idx])-target[idx]).square().sum();loss.backward()
        grad=weighted_gradient_mean(model.weight.grad.reshape(-1),n)
        ref=torch.nn.Linear(2,1,bias=False,dtype=torch.float64);ref.weight.data.fill_(.25);(ref(data)-target).square().mean().backward()
        torch.testing.assert_close(grad,ref.weight.grad.reshape(-1))
        with torch.no_grad():model.weight.sub_(.1*grad.reshape_as(model.weight));ref.weight.sub_(.1*ref.weight.grad)
        torch.testing.assert_close(model.weight,ref.weight)
        if rank==0:print('two-rank Gloo weighted mean, rejection, model update: PASS',flush=True)
    finally:dist.destroy_process_group()
