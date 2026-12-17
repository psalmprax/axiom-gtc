"""CPU rowwise INT8/INT16 vocabulary tables; no permanent dense reconstruction."""
import torch
from torch import nn
from torch.nn import functional as F
class VocabTable(nn.Module):
    def __init__(self,q,s):
        super().__init__()
        if q.device.type!='cpu' or q.dtype not in (torch.int8,torch.int16) or q.ndim!=2 or not 1<=q.shape[0]<=262144 or not 1<=q.shape[1]<=8192 or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(len(q),) or not torch.isfinite(s).all().item() or (s<=0).any().item():raise ValueError('vocabulary payload')
        self.register_buffer('q',q);self.register_buffer('s',s)
    @property
    def logical_bytes(self):return self.q.numel()*self.q.element_size()+4*self.s.numel()
    @classmethod
    def quantize(cls,w,chunk=1024,*,bits=8):
        if w.device.type!='cpu' or w.dtype!=torch.float32 or w.ndim!=2 or not 1<=w.shape[0]<=262144 or not 1<=w.shape[1]<=8192 or type(chunk) is not int or not 1<=chunk<=4096 or bits not in (8,16):raise ValueError('vocabulary weight')
        dtype=torch.int8 if bits==8 else torch.int16;limit=2**(bits-1)-1
        q=torch.empty(w.shape,dtype=dtype);s=torch.empty(len(w),dtype=torch.float32);err=0.
        for i in range(0,len(w),chunk):
            z=w[i:i+chunk].detach()
            if not torch.isfinite(z).all().item():raise ValueError('nonfinite vocabulary')
            sc=(z.abs().amax(1)/limit).clamp_min(torch.finfo(torch.float32).tiny)
            v=(z/sc[:,None]).round().clamp(-limit,limit).to(dtype)
            # Try an exactly representable binary scale. Select per row by
            # actual max reconstruction error, never worse than absmax.
            # This preserves integer-lattice tables that absmax would perturb.
            binary=torch.exp2(torch.ceil(torch.log2(sc))).clamp_min(torch.finfo(torch.float32).tiny)
            vb=(z/binary[:,None]).round().clamp(-limit,limit).to(dtype)
            e0=(z-v.float()*sc[:,None]).abs().amax(1)
            e1=(z-vb.float()*binary[:,None]).abs().amax(1)
            use=torch.isfinite(binary)&torch.isfinite(e1)&(e1<=e0)
            v=torch.where(use[:,None],vb,v);sc=torch.where(use,binary,sc)
            q[i:i+len(z)]=v;s[i:i+len(z)]=sc;err=max(err,float(torch.where(use,e1,e0).max()))
        return cls(q,s),err
    def lookup(self,ids):
        if ids.device.type!='cpu' or ids.dtype not in (torch.int32,torch.int64) or ids.numel()>1000000 or ids.numel()*self.q.shape[1]>20000000:raise ValueError('embedding domain')
        if ids.numel() and (ids.min().item()<0 or ids.max().item()>=len(self.q)):raise ValueError('embedding index')
        return self.q[ids].float()*self.s[ids][...,None]
    def project(self,x,chunk=1024):
        if x.device.type!='cpu' or x.dtype!=torch.float32 or x.shape[-1]!=self.q.shape[1] or x.requires_grad or x.numel()//x.shape[-1]*len(self.q)>20000000 or type(chunk) is not int or not 1<=chunk<=4096:raise ValueError('head domain')
        xx=x.reshape(-1,x.shape[-1]);y=torch.empty((len(xx),len(self.q)),dtype=torch.float32)
        for i in range(0,len(self.q),chunk):
            w=self.q[i:i+chunk].float()*self.s[i:i+chunk,None];y[:,i:i+len(w)]=xx@w.T
        return y.reshape(*x.shape[:-1],len(self.q))
class PackedEmbedding(nn.Module):
    def __init__(self,t):super().__init__();self.table=t;self.num_embeddings,self.embedding_dim=t.q.shape
    def forward(self,x):return self.table.lookup(x)
class PackedHead(nn.Module):
    def __init__(self,t,library=None,workspace=None):
        super().__init__();self.table=t;self.out_features,self.in_features=t.q.shape;self._ops=[];self.route_counts={}
        if library is not None and t.q.dtype==torch.int8:
            from .mixed_precision import MixedLinear
            from .residual_int8 import ResidualInt8
            # Views of existing INT8 vocabulary, no duplicated weights.
            chunk=min(1024,2000000//self.in_features)
            for i in range(0,self.out_features,chunk):
                q=t.q[i:i+chunk];s=t.s[i:i+chunk];p=MixedLinear.__new__(MixedLinear)
                p.n=self.in_features;p.o=len(q);p._dense=None;p._precision='highest';p.counts={8:p.o}
                ids=torch.arange(p.o);p.parts=[(8,ids,q,s)];p.storage_bytes=q.numel()+s.numel()*4+ids.numel()*8
                self._ops.append(ResidualInt8(p,library,min_rows=1,workspace=workspace))
    def forward(self,x):
        if not self._ops:return self.table.project(x)
        from .residual_int8 import prepare_residual
        if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or not x.ndim or x.shape[-1]!=self.in_features or x.requires_grad or x.numel()//self.in_features*self.out_features>20000000:raise ValueError('head domain')
        xx=x.reshape(-1,self.in_features)
        if not len(xx) or torch.get_float32_matmul_precision()!='highest' or torch.is_autocast_enabled('cpu'):return self.table.project(x)
        maxrows=min(1024,200000000//(self.in_features*max(p.plan.o for p in self._ops)))
        y=torch.empty((len(xx),self.out_features),dtype=torch.float32)
        for start in range(0,len(xx),maxrows):
            z=xx[start:start+maxrows];prepared=prepare_residual(z);col=0
            for p in self._ops:
                part,info=p._run(z,prepared);key=info['route'];self.route_counts[key]=self.route_counts.get(key,0)+1
                y[start:start+len(z),col:col+p.plan.o]=part;col+=p.plan.o
        return y.reshape(*x.shape[:-1],self.out_features)

def export_vocab(model,root,*,bits=8):
    from safetensors.torch import save_file
    e=model.get_input_embeddings();h=model.get_output_embeddings()
    if type(e) is not nn.Embedding or type(h) is not nn.Linear or h.bias is not None or e.max_norm is not None or e.weight.shape!=h.weight.shape:raise ValueError('unsupported embedding/head architecture')
    names={id(m):n for n,m in model.named_modules()};en,hn=names[id(e)],names[id(h)]
    tied=e.weight is h.weight or e.weight.data_ptr()==h.weight.data_ptr()
    tables={};errors={}
    for name,w in [('embedding',e.weight),('head',h.weight)]:
        if name=='head' and tied:continue
        t,err=VocabTable.quantize(w,bits=bits);tables[name+'_q']=t.q;tables[name+'_s']=t.s;errors[name]=err
    save_file(tables,str(root/'vocab.safetensors'))
    return {'embedding':en,'head':hn,'tied':tied,'shape':list(e.weight.shape),'logical_bytes':sum(t.numel()*t.element_size() for t in tables.values()),'max_weight_error':errors}

def restore_vocab(model,root,info,*,library=None,workspace=None):
    from safetensors.torch import load_file
    if type(info) is not dict or set(info)!={'embedding','head','tied','shape','logical_bytes','max_weight_error'} or type(info['tied']) is not bool or not all(type(info[k]) is str and info[k] for k in ('embedding','head')) or info['embedding']==info['head']:raise ValueError('vocab manifest')
    e=model.get_submodule(info['embedding']);h=model.get_submodule(info['head'])
    if type(e) is not nn.Embedding or type(h) is not nn.Linear or h.bias is not None or list(e.weight.shape)!=info['shape'] or list(h.weight.shape)!=info['shape']:raise ValueError('vocab architecture')
    file=root/'vocab.safetensors'
    if file.stat().st_size>2_000_100_000:raise ValueError('vocab size')
    d=load_file(str(file),device='cpu');keys={'embedding_q','embedding_s'}| (set() if info['tied'] else {'head_q','head_s'})
    if set(d)!=keys or sum(t.numel()*t.element_size() for t in d.values())!=info['logical_bytes']:raise ValueError('vocab payload contract')
    a=VocabTable(d['embedding_q'],d['embedding_s']);b=a if info['tied'] else VocabTable(d['head_q'],d['head_s'])
    if list(a.q.shape)!=info['shape'] or list(b.q.shape)!=info['shape']:raise ValueError('vocab dimensions')
    for name,mod in ((info['embedding'],PackedEmbedding(a)),(info['head'],PackedHead(b,library,workspace))):
        parent,_,key=name.rpartition('.');setattr(model.get_submodule(parent),key,mod)
    return {k for k in model.state_dict() if k.startswith(info['embedding']+'.table.') or k.startswith(info['head']+'.table.')}
