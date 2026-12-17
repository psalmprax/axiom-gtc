"""Direct compressed model bundle for a caller-supplied meta skeleton.

Export is offline and may hold dense weights. Restore uses a trusted factory,
strict state assignment and separate non-executable packed plan files.
Only CPU FP32 linear substitutions are supported. No pickle or remote code.
"""
import json
from pathlib import Path
from .compressed_checkpoint import save_plan,load_plan

def _layer(model,name):
    import torch
    if not isinstance(name,str) or not name or any(not p for p in name.split('.')):raise ValueError('invalid module path')
    layer=model.get_submodule(name)
    if type(layer) is not torch.nn.Linear or layer.weight.dtype!=torch.float32:raise ValueError('require FP32 linear')
    return layer

def save_bundle(model,plans,path):
    import torch
    from safetensors.torch import save_file
    if type(plans) is not dict or not 1<=len(plans)<=256 or any(m.training for m in model.modules()) or any(p.requires_grad or p.device.type!='cpu' for p in model.parameters()):raise ValueError('require frozen CPU model')
    for name,p in plans.items():
        l=_layer(model,name)
        if (p.n,p.o)!=(l.in_features,l.out_features):raise ValueError('plan dimensions')
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    names=sorted(plans)
    for i,name in enumerate(names):save_plan(plans[name],path/f'plan-{i}.safetensors')
    omitted={name+'.weight' for name in names}
    state={k:v.detach().contiguous().clone() for k,v in model.state_dict().items() if k not in omitted}
    if not state or any(v.device.type!='cpu' for v in state.values()) or sum(v.numel()*v.element_size() for v in state.values())>2_000_000_000:raise ValueError('bundle dense-state budget')
    save_file(state,str(path/'state.safetensors'))
    (path/'manifest.json').write_text(json.dumps({'version':1,'linears':names}),encoding='utf-8')

def load_bundle(factory,path,library,*,max_rows=32,kernel='batch'):
    import torch
    from safetensors.torch import load_file
    from .packed_batch import PackedBatch
    from .packed_tiled import PackedTiled
    from .packed_prefill import PackedPrefill,PrefillWorkspace
    from .residual_int8 import ResidualInt8
    if kernel not in ('batch','tiled','prefill','int8'):raise ValueError('bundle kernel')
    workspace=PrefillWorkspace() if kernel in ('prefill','int8') else None
    path=Path(path)
    if (path/'manifest.json').stat().st_size>65536 or (path/'state.safetensors').stat().st_size>2_000_100_000:raise ValueError('bundle file budget')
    m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    names=m.get('linears') if isinstance(m,dict) and m.get('version')==1 else None
    if type(names) is not list or not 1<=len(names)<=256 or any(type(n) is not str for n in names) or names!=sorted(set(names)):raise ValueError('bundle manifest')
    model=factory().eval()
    if any(p.device.type!='meta' for p in model.parameters()):raise ValueError('factory must create meta parameters without dense allocation')
    class Packed(torch.nn.Module):
        def __init__(self,l,plan):
            super().__init__();self.n=l.in_features;self.plan=plan
            self.register_buffer('bias',None if l.bias is None else torch.empty_like(l.bias,device='meta'))
        def forward(self,x):
            y=self.plan.apply(x.reshape(-1,self.n)).reshape(*x.shape[:-1],-1)
            return y if self.bias is None else y+self.bias
    for i,name in enumerate(names):
        l=_layer(model,name);p=load_plan(path/f'plan-{i}.safetensors')
        if (p.n,p.o)!=(l.in_features,l.out_features):raise ValueError('plan shape mismatch')
        parent,_,key=name.rpartition('.');setattr(model.get_submodule(parent),key,Packed(l,PackedBatch(p,library,max_rows=max_rows) if kernel=='batch' else PackedTiled(p,library) if kernel=='tiled' else PackedPrefill(p,library,workspace=workspace) if kernel=='prefill' else ResidualInt8(p,library,workspace=workspace)))
    state=load_file(str(path/'state.safetensors'),device='cpu')
    expected=model.state_dict()
    if set(state)!=set(expected) or any(t.shape!=expected[k].shape or t.dtype!=expected[k].dtype for k,t in state.items()):raise ValueError('bundle state contract')
    model.load_state_dict(state,strict=True,assign=True);model.requires_grad_(False)
    if any(t.device.type!='cpu' for t in (*model.parameters(),*model.buffers())):raise ValueError('unrestored parameter or buffer')
    return model
