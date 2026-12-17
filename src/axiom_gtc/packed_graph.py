"""Explicit bounded FX lowering of frozen packed linear graphs."""
def compile_packed_graph(model,calibration,library,*,max_rows=32):
    import torch
    from .whole_graph import compile_shared_graph
    from .mixed_precision import MixedLinear
    from .packed_batch import PackedBatch
    g,report=compile_shared_graph(model)
    class Packed(torch.nn.Module):
        def __init__(self,layer,plan):
            super().__init__();self.plan=plan;self.n=layer.in_features
            self.register_buffer('bias',None if layer.bias is None else layer.bias.detach().clone())
        def forward(self,x):
            y=self.plan.apply(x.reshape(-1,self.n)).reshape(*x.shape[:-1],-1)
            return y if self.bias is None else y+self.bias
    replaced=0
    for name,l in list(g.named_modules()):
        if type(l) is not torch.nn.Linear or name not in calibration:continue
        if l.weight.device.type!='cpu' or l.weight.dtype!=torch.float32:raise ValueError('packed graph requires CPU FP32')
        a,b=calibration[name];p=PackedBatch(MixedLinear(l.weight.detach(),a,b),library,max_rows=max_rows)
        parent,_,key=name.rpartition('.');setattr(g.get_submodule(parent),key,Packed(l,p));replaced+=1
    return g,{**report,'packed_linears':replaced}
