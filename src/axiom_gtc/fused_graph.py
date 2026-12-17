"""Bounded frozen FX packed-linear and single-use ReLU fusion."""
def compile_fused_graph(model,calibration,library,*,atol=.02,rtol=.02):
    import torch
    from .whole_graph import compile_shared_graph
    from .mixed_precision import MixedLinear
    from .packed_tiled import PackedTiled
    g,report=compile_shared_graph(model)
    class Fused(torch.nn.Module):
        def __init__(self,l,p,relu):
            super().__init__();self.plan=p;self.n=l.in_features;self.relu=relu
            self.register_buffer('bias',None if l.bias is None else l.bias.detach().clone())
        def forward(self,x):
            return self.plan.apply(x.reshape(-1,self.n),bias=self.bias,relu=self.relu).reshape(*x.shape[:-1],-1)
    calls={}
    for node in g.graph.nodes:
        if node.op=='call_module':calls.setdefault(node.target,[]).append(node)
    replaced=fused=0
    for name,l in list(g.named_modules()):
        if type(l) is not torch.nn.Linear or name not in calibration:continue
        if l.weight.device.type!='cpu' or l.weight.dtype!=torch.float32:raise ValueError('require frozen CPU FP32')
        a,b=calibration[name];p=PackedTiled(MixedLinear(l.weight.detach(),a,b,atol=atol,rtol=rtol),library)
        nodes=calls.get(name,[]);activation=None
        if len(nodes)==1 and len(nodes[0].users)==1:
            u=next(iter(nodes[0].users))
            if u.args==(nodes[0],) and not u.kwargs and (u.op=='call_module' and type(g.get_submodule(u.target)) is torch.nn.ReLU and not g.get_submodule(u.target).inplace or u.op=='call_function' and u.target in (torch.relu,torch.nn.functional.relu)):
                activation=u
        parent,_,key=name.rpartition('.');setattr(g.get_submodule(parent),key,Fused(l,p,activation is not None));replaced+=1
        if activation is not None:
            activation.replace_all_uses_with(nodes[0]);g.graph.erase_node(activation);fused+=1
    g.delete_all_unused_submodules();g.graph.lint();g.recompile()
    return g,{**report,'packed_linears':replaced,'fused_relu':fused}
