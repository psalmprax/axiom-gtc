"""CPU rowwise INT8 vocabulary tables; no permanent dense reconstruction."""
import torch
from torch import nn
from torch.nn import functional as F
class VocabTable(nn.Module):
    def __init__(self,q,s):
        super().__init__()
        if q.device.type!='cpu' or q.dtype!=torch.int8 or q.ndim!=2 or not 1<=q.shape[0]<=262144 or not 1<=q.shape[1]<=8192 or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(len(q),) or not torch.isfinite(s).all().item() or (s<=0).any().item():raise ValueError('vocabulary payload')
        self.register_buffer('q',q);self.register_buffer('s',s)
    @property
    def logical_bytes(self):return self.q.numel()+4*self.s.numel()
    @classmethod
    def quantize(cls,w,chunk=1024):
        if w.device.type!='cpu' or w.dtype!=torch.float32 or w.ndim!=2 or not 1<=w.shape[0]<=262144 or not 1<=w.shape[1]<=8192 or type(chunk) is not int or not 1<=chunk<=4096:raise ValueError('vocabulary weight')
        q=torch.empty(w.shape,dtype=torch.int8);s=torch.empty(len(w),dtype=torch.float32);err=0.
        for i in range(0,len(w),chunk):
            z=w[i:i+chunk].detach()
            if not torch.isfinite(z).all().item():raise ValueError('nonfinite vocabulary')
            sc=(z.abs().amax(1)/127).clamp_min(torch.finfo(torch.float32).tiny)
            v=(z/sc[:,None]).round().clamp(-127,127).to(torch.int8)
            # Try an exactly representable binary scale. Select per row by
            # actual max reconstruction error, never worse than absmax.
            # This preserves integer-lattice tables that absmax would perturb.
            binary=torch.exp2(torch.ceil(torch.log2(sc))).clamp_min(torch.finfo(torch.float32).tiny)
            vb=(z/binary[:,None]).round().clamp(-127,127).to(torch.int8)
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
    def __init__(self,t):super().__init__();self.table=t;self.out_features,self.in_features=t.q.shape
    def forward(self,x):return self.table.project(x)

def export_vocab(model,root):
    from safetensors.torch import save_file
    e=model.get_input_embeddings();h=model.get_output_embeddings()
    if type(e) is not nn.Embedding or type(h) is not nn.Linear or h.bias is not None or e.max_norm is not None or e.weight.shape!=h.weight.shape:raise ValueError('unsupported embedding/head architecture')
    names={id(m):n for n,m in model.named_modules()};en,hn=names[id(e)],names[id(h)]
    tied=e.weight is h.weight or e.weight.data_ptr()==h.weight.data_ptr()
    tables={};errors={}
    for name,w in [('embedding',e.weight),('head',h.weight)]:
        if name=='head' and tied:continue
        t,err=VocabTable.quantize(w);tables[name+'_q']=t.q;tables[name+'_s']=t.s;errors[name]=err
    save_file(tables,str(root/'vocab.safetensors'))
    return {'embedding':en,'head':hn,'tied':tied,'shape':list(e.weight.shape),'logical_bytes':sum(t.numel()*t.element_size() for t in tables.values()),'max_weight_error':errors}

def restore_vocab(model,root,info):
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
    for name,mod in ((info['embedding'],PackedEmbedding(a)),(info['head'],PackedHead(b))):
        parent,_,key=name.rpartition('.');setattr(model.get_submodule(parent),key,mod)
    return {k for k in model.state_dict() if k.startswith(info['embedding']+'.table.') or k.startswith(info['head']+'.table.')}
