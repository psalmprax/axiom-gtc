"""Streaming sharded CPU compressed model export and meta-device restore.

The caller supplies a trusted architecture factory. Selected linears are
exported in bounded row shards; only unselected state remains dense.
"""
import json
from pathlib import Path
from .compressed_checkpoint import save_plan,load_plan
from .model_bundle import _layer

MAX_SHARDS=4096
MAX_BYTES=8_000_000_000
def export_sharded(model,calibrations,path,*,atol=.03,rtol=.03,compress_vocab=False,vocab_bits=8,precision_ladder=(4,8,32),adaptive=False):
    import torch
    from safetensors.torch import save_file
    from .mixed_precision import MixedLinear
    if type(calibrations) is not dict or not 1<=len(calibrations)<=512 or any(m.training for m in model.modules()) or any(p.requires_grad or p.device.type!='cpu' for p in model.parameters()):raise ValueError('frozen CPU model required')
    root=Path(path);root.mkdir(parents=True,exist_ok=False)
    manifest=[];index=0;original=stored=0
    for name in sorted(calibrations):
        l=_layer(model,name);a,b=calibrations[name];n=l.in_features;o=l.out_features
        if n>65536 or l.weight.numel()>100000000 or a.ndim!=2 or b.ndim!=2 or min(len(a),len(b))<1:raise ValueError('shard calibration')
        chunk=min(4000000//n,200000000//(n*max(len(a),len(b))))
        if chunk<1:raise ValueError('shard work budget')
        # Scale the absolute row budget by the RMS response of this layer.
        # Only calibration activations set the budget; holdout can veto a row.
        layer_atol = atol
        if adaptive:
            energy = sum(float((a @ w.T).double().square().sum())
                         for w in l.weight.split(chunk))
            layer_atol *= (energy / (len(a) * o)) ** .5
        start=index;payload=0;packed_rows=0
        for w in l.weight.split(chunk):
            if index>=MAX_SHARDS:raise ValueError('shard count')
            p=MixedLinear(w.detach(),a,b,atol=layer_atol,rtol=rtol,precision_ladder=precision_ladder)
            file=root/f'part-{index}.safetensors';save_plan(p,file)
            payload+=p.storage_bytes;packed_rows+=p.counts.get(4,0)+p.counts.get(8,0);index+=1
        original+=l.weight.numel()*4;stored+=payload
        if stored>MAX_BYTES:raise ValueError('bundle payload budget')
        manifest.append(dict(name=name,n=n,o=o,start=start,count=index-start,packed_rows=packed_rows))
    omitted={x['name']+'.weight' for x in manifest};vocab=None
    if compress_vocab:
        from .packed_vocab import export_vocab
        vocab=export_vocab(model,root,bits=vocab_bits)
        names={vocab['embedding']+'.weight',vocab['head']+'.weight'}
        if names&omitted:raise ValueError('vocab overlap')
        omitted|=names
    state={k:v.detach().contiguous().clone() for k,v in model.state_dict().items() if k not in omitted}
    dense_bytes=sum(v.numel()*v.element_size() for v in state.values())
    if dense_bytes>2_000_000_000 or dense_bytes+stored+(0 if vocab is None else vocab['logical_bytes'])>MAX_BYTES:raise ValueError('remaining state budget')
    save_file(state,str(root/'state.safetensors'))
    (root/'manifest.json').write_text(json.dumps({'version':2,'linears':manifest,**({'vocab':vocab} if vocab is not None else {})}),encoding='utf-8')
    return dict(linears=len(manifest),shards=index,selected_dense_bytes=original,selected_payload_bytes=stored,remaining_state_bytes=dense_bytes,packed_rows=sum(x['packed_rows'] for x in manifest),vocab=vocab)

def restore_sharded(factory,path,library,*,kernel='prefill',_native_stream=False):
    import torch
    from safetensors.torch import load_file
    from .packed_tiled import PackedTiled
    from .packed_prefill import PackedPrefill,PrefillWorkspace
    from .residual_int8 import ResidualInt8,prepare_residual
    if kernel not in ('prefill','tiled','int8'):raise ValueError('sharded kernel')
    root=Path(path)
    if (root/'manifest.json').stat().st_size>262144 or (root/'state.safetensors').stat().st_size>2_000_100_000:raise ValueError('bundle file budget')
    data=json.loads((root/'manifest.json').read_text(encoding='utf-8'));rows=data.get('linears') if isinstance(data,dict) and data.get('version')==2 else None
    if type(rows) is not list or not 1<=len(rows)<=512:raise ValueError('bundle manifest')
    index=0;names=[];total=(root/'state.safetensors').stat().st_size
    for r in rows:
        if type(r) is not dict or set(r)!={'name','n','o','start','count','packed_rows'} or type(r['name']) is not str or any(type(r[k]) is not int for k in ('n','o','start','count','packed_rows')) or r['start']!=index or not 1<=r['count']<=MAX_SHARDS-index or not 1<=r['n']<=65536 or not 1<=r['o']<=100000000//r['n'] or not 0<=r['packed_rows']<=r['o']:raise ValueError('shard manifest')
        names.append(r['name'])
        for i in range(index,index+r['count']):
            size=(root/f'part-{i}.safetensors').stat().st_size
            if size>40000000:raise ValueError('part file budget')
            total+=size
        index+=r['count']
    if names!=sorted(set(names)) or total>MAX_BYTES:raise ValueError('bundle budget or duplicate names')
    model=factory().eval()
    if any(p.device.type!='meta' for p in model.parameters()):raise ValueError('meta factory required')
    workspace=PrefillWorkspace()
    class Block(torch.nn.Module):
        def __init__(self,l,ops):
            super().__init__();self.n=l.in_features;self.ops=ops;self.route_counts={}
            self.register_buffer('bias',None if l.bias is None else torch.empty_like(l.bias,device='meta'))
        def forward(self,x):
            if _native_stream:raise RuntimeError('native transfer placeholder is not executable')
            xx=x.reshape(-1,self.n)
            # Bound work per shard independently of the prompt length.
            # Prepare each activation tile once, share across output shards.
            maxrows=min(1024,200000000//max(p.plan.n*p.plan.o for p in self.ops))
            width=sum(p.plan.o for p in self.ops)
            if not len(xx) or len(xx)*width>20000000:raise ValueError('sharded activation output budget')
            y=torch.empty((len(xx),width),dtype=xx.dtype,device=xx.device)
            for start in range(0,len(xx),maxrows):
                tile=xx[start:start+maxrows];prepared=prepare_residual(tile) if kernel=='int8' else None;col=0
                for p in self.ops:
                    if kernel=='int8':
                        z,info=p._run(tile,prepared);key=info['route'];self.route_counts[key]=self.route_counts.get(key,0)+1
                    else:z=p.apply(tile)
                    y[start:start+len(tile),col:col+p.plan.o]=z;col+=p.plan.o
            y=y.reshape(*x.shape[:-1],width)
            return y if self.bias is None else y+self.bias
    for r in rows:
        name=r['name'];l=_layer(model,name)
        if (l.in_features,l.out_features)!=(r['n'],r['o']):raise ValueError('architecture mismatch')
        def plans(r=r):
            out=packed=0
            for i in range(r['start'],r['start']+r['count']):
                p=load_plan(root/f'part-{i}.safetensors')
                if p.n!=r['n'] or out+p.o>r['o']:raise ValueError('shard dimensions')
                out+=p.o;packed+=p.counts.get(4,0)+p.counts.get(8,0)
                yield p
                del p
            if out!=r['o'] or packed!=r['packed_rows']:raise ValueError('shard partition')
        if _native_stream:
            # One-shot transfer iterator, not a normal inference module. Every
            # shard is validated before upload; final partition is checked on exhaustion.
            from types import SimpleNamespace
            ops=(SimpleNamespace(plan=p) for p in plans())
        else:
            ops=[PackedPrefill(p,library,workspace=workspace) if kernel=='prefill' else PackedTiled(p,library) if kernel=='tiled' else ResidualInt8(p,library,min_rows=1,workspace=workspace) for p in plans()]
        parent,_,key=name.rpartition('.');setattr(model.get_submodule(parent),key,Block(l,ops))
    vocab_keys=set()
    if 'vocab' in data:
        from .packed_vocab import restore_vocab
        vocab_keys=restore_vocab(model,root,data['vocab'],library=library if kernel=='int8' else None,workspace=workspace)
    state=load_file(str(root/'state.safetensors'),device='cpu');expected=model.state_dict()
    for key in vocab_keys:state[key]=expected[key]
    if set(state)!=set(expected) or any(t.shape!=expected[k].shape or t.dtype!=expected[k].dtype for k,t in state.items()):raise ValueError('state contract')
    model.load_state_dict(state,assign=True,strict=True);model.requires_grad_(False)
    if any(t.device.type!='cpu' for t in (*model.parameters(),*model.buffers())):raise ValueError('unrestored parameter or buffer')
    return model
