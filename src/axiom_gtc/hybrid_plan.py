"""Reusable multi-shape plans with explicit no-timing policy and frozen FX rewrite."""
from threading import RLock

class ReusableProjection:
    def __init__(self,w,*,library=None,strategy='auto'):
        import torch
        from .hybrid_factor import FactorProjection
        from .hybrid_neural import _Route
        if not isinstance(w,torch.Tensor) or w.device.type not in ('cpu','cuda') or w.dtype!=torch.int8 or w.ndim!=2 or not w.numel() or w.numel()>10000000 or w.shape[1]>65536 or w.min().item()<-8 or w.max().item()>7 or strategy not in ('auto','factor','torch','packed','expanded'):raise ValueError('invalid projection weights or strategy')
        self.o,self.n=w.shape;self.device=w.device;self._lock=RLock();self._closed=False;self._factor=None;self._route=None;self._dense=None
        if strategy in ('auto','factor') and max(w.shape)<=4096 and w.numel()<=4000000:
            try:f=FactorProjection(w)
            except ValueError:
                if strategy=='factor':raise
            else:
                if strategy=='factor' or (f.storage_bytes<w.numel() and f.rank*(self.n+self.o)*4<self.n*self.o):self._factor=f
        if strategy=='factor' and self._factor is None:raise ValueError('factor budget')
        if self._factor is not None:self.route='factor';self.storage_bytes=self._factor.storage_bytes
        elif strategy in ('packed','expanded'):
            if library is None or w.device.type!='cpu':raise ValueError('native CPU plan requires library')
            self._route=_Route(strategy,w.contiguous().numpy(),library);self.route=strategy;self.storage_bytes=self._route.bytes
        elif w.device.type=='cpu':
            self._route=_Route('torch',w.contiguous().numpy(),None);self.route='torch';self.storage_bytes=self._route.bytes
        else:
            self._dense=w.double().T.contiguous();self.route='torch-fp64';self.storage_bytes=self._dense.numel()*8
    def apply(self,x,*,zero_point=0):
        import torch
        if not isinstance(x,torch.Tensor) or x.device!=self.device or x.dtype!=torch.int8 or x.ndim<2 or x.shape[-1]!=self.n or not x.numel() or max(x.numel(),x.numel()//self.n*self.o)>10000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('projection input budget')
        rows=x.numel()//self.n
        if rows*self.n*self.o>200000000 and self._factor is None:raise ValueError('dense work budget')
        with self._lock:
            if self._closed:raise ValueError('projection closed')
            if self._factor is not None:return self._factor.apply(x,zero_point=zero_point)
            if self._route is not None:y=self._route.apply(x.reshape(rows,self.n).contiguous(),zero_point)
            else:y=((x.reshape(rows,self.n).double()-zero_point)@self._dense).long()
            return y.reshape(*x.shape[:-1],self.o)
    def close(self):
        with self._lock:
            if self._route is not None:self._route.close()
            self._route=self._dense=self._factor=None;self._closed=True
    def __enter__(self):
        if self._closed:raise ValueError('projection closed')
        return self
    def __exit__(self,*args):self.close()
    def __reduce_ex__(self,protocol):raise TypeError('projection cannot be copied')


def compile_frozen_fx(model):
    """Trace trusted frozen eval modules; rewrite Linear calls only.

    Other traced operators remain Torch. This is not a general compiler;
    Python data-dependent control flow and hooks are unsupported.
    """
    import torch,copy
    from .hybrid_neural import compile_frozen_sequential
    if not isinstance(model,torch.nn.Module) or any(m.training or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in model.modules()) or any(p.requires_grad for p in model.parameters()):raise ValueError('require frozen eval graph without hooks')
    traced=torch.fx.symbolic_trace(copy.deepcopy(model));report=[];seen=set()
    if len(list(traced.graph.nodes))>1024:raise ValueError('FX graph size budget')
    for node in traced.graph.nodes:
        if node.op!='call_module' or node.target in seen:continue
        seen.add(node.target);layer=traced.get_submodule(node.target)
        if type(layer) is not torch.nn.Linear:continue
        seq,info=compile_frozen_sequential(torch.nn.Sequential(layer).eval())
        if info[0]['new_bytes']<info[0]['old_bytes']:
            parent,_,key=node.target.rpartition('.');setattr(traced.get_submodule(parent),key,seq[0])
        report.append({'target':node.target,**info[0]})
    traced.graph.lint();traced.recompile();return traced,report
