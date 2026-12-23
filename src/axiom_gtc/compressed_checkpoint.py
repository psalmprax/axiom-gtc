"""Non-executable compressed projection checkpoint; no dense reconstruction.

Safetensors is an optional dependency. This format stores a calibrated plan,
not its accuracy certificate; it does not authenticate its producer.
"""
import json
from pathlib import Path
from .mixed_precision import MixedLinear

def save_plan(plan,path):
    from safetensors.torch import save_file
    tensors={};bits=[]
    if plan._dense is not None:tensors['dense']=plan._dense.contiguous()
    else:
        for b,ids,v,s in plan.parts:
            bits.append(b);tensors[f'i{b}']=ids.contiguous();tensors[f'w{b}']=v.contiguous()
            if s is not None:tensors[f's{b}']=s.contiguous()
    save_file(tensors,str(path),metadata={'axiom':json.dumps(dict(version=1,n=plan.n,o=plan.o,precision=plan._precision,bits=bits))})

def load_plan(path):
    import torch
    from safetensors import safe_open
    path=Path(path)
    if path.stat().st_size>40000000:raise ValueError('checkpoint file budget')
    with safe_open(str(path),framework='pt',device='cpu') as f:
        m=json.loads((f.metadata() or {}).get('axiom','null'))
        if not isinstance(m,dict) or m.get('version')!=1:raise ValueError('checkpoint version')
        n,o=m.get('n'),m.get('o');bits=m.get('bits');prec=m.get('precision')
        if type(n) is not int or type(o) is not int or min(n,o)<1 or n*o>4000000 or prec not in ('highest','high','medium') or type(bits) is not list or any(type(b) is not int or b not in (4,8,16,32) for b in bits) or bits!=sorted(set(bits)):raise ValueError('checkpoint metadata')
        p=MixedLinear.__new__(MixedLinear);p.n=n;p.o=o;p._precision=prec;p._dense=None;p.parts=[];p.counts={};p.storage_bytes=0
        def get(key,shape,dtype):
            if tuple(f.get_slice(key).get_shape())!=shape:raise ValueError('checkpoint shape')
            t=f.get_tensor(key)
            if t.dtype!=dtype:raise ValueError('checkpoint dtype')
            return t
        if not bits:
            if set(f.keys())!={'dense'}:raise ValueError('checkpoint keys')
            p._dense=get('dense',(o,n),torch.float32)
            if not torch.isfinite(p._dense).all().item():raise ValueError('nonfinite weights')
            p.counts={32:o};p.storage_bytes=o*n*4
            return p
        keys={f'{a}{b}' for b in bits for a in ('i','w')}|{f's{b}' for b in bits if b!=32}
        if set(f.keys())!=keys:raise ValueError('checkpoint keys')
        allids=[]
        for b in bits:
            sh=f.get_slice(f'i{b}').get_shape()
            if len(sh)!=1 or not 1<=sh[0]<=o:raise ValueError('row count')
            k=sh[0];ids=get(f'i{b}',(k,),torch.int64)
            if ids.min().item()<0 or ids.max().item()>=o:raise ValueError('row ids')
            v=get(f'w{b}',(k,(n+1)//2 if b==4 else n),{4:torch.uint8,8:torch.int8,16:torch.int16,32:torch.float32}[b])
            s=None if b==32 else get(f's{b}',(k,),torch.float32)
            if (s is not None and (not torch.isfinite(s).all().item() or (s<=0).any().item() or (s>torch.finfo(torch.float32).max/(32768 if b==16 else 128)).any().item())) or (b==32 and not torch.isfinite(v).all().item()):raise ValueError('nonfinite payload')
            allids.extend(ids.tolist());p.parts.append((b,ids,v,s));p.counts[b]=k;p.storage_bytes+=ids.numel()*8+v.numel()*v.element_size()+(0 if s is None else s.numel()*4)
        if sorted(allids)!=list(range(o)):raise ValueError('row partition')
        return p
