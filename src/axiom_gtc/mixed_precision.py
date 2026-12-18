"""Per-output-row mixed precision with explicit calibration and holdout bounds."""
class MixedLinear:
    def __init__(self,w,training,holdout,*,atol=.02,rtol=.02,precision_ladder=(4,8,32)):
        import torch,math
        from .neural_backend import pack_int4
        if any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.dtype!=torch.float32 or t.ndim!=2 or t.requires_grad or not t.numel() or t.numel()>4000000 or not torch.isfinite(t).all().item() for t in (w,training,holdout)) or training.shape[1]!=w.shape[1] or holdout.shape[1]!=w.shape[1] or torch.equal(training,holdout) or not math.isfinite(atol) or not math.isfinite(rtol) or atol<0 or rtol<0 or max(training.shape[0],holdout.shape[0])*w.numel()>200000000:raise ValueError('invalid precision calibration')
        if type(precision_ladder) is not tuple or precision_ladder not in ((4,8,32),(4,8,16,32),(8,16,32),(16,32)):raise ValueError('precision ladder')
        self.o,self.n=w.shape;self.parts=[];self.storage_bytes=0;self.counts={};remaining=torch.arange(self.o)
        self._precision=torch.get_float32_matmul_precision()
        if torch.is_autocast_enabled('cpu'):raise ValueError('calibrate without autocast')
        ref=training@w.T;held=holdout@w.T
        if not torch.isfinite(ref).all() or not torch.isfinite(held).all():raise ValueError('reference overflow')
        self._dense=None
        for bits in precision_ladder:
            v=w[remaining];scale=None
            if not len(v):break
            if bits<32:
                limit=2**(bits-1)-1;scale=(v.abs().amax(1)/limit).clamp_min(1e-30);q=(v/scale[:,None]).round().clamp(-limit,limit).to(torch.int16 if bits==16 else torch.int8);recon=q.float()*scale[:,None]
                def ok(x,y):
                    e=(x@recon.T-y[:,remaining]).abs();return (e<=atol+rtol*y[:,remaining].abs()).all(0)
                good=ok(training,ref)&ok(holdout,held)
            else:good=torch.ones(len(v),dtype=torch.bool);q=v
            ids=remaining[good];self.counts[bits]=len(ids)
            if len(ids):
                values=q[good].contiguous();sc=None if scale is None else scale[good].clone()
                if bits==4:values=torch.from_numpy(pack_int4(values.numpy()))
                self.parts.append((bits,ids.clone(),values,sc));self.storage_bytes+=ids.numel()*8+values.numel()*values.element_size()+(0 if sc is None else sc.numel()*4)
            remaining=remaining[~good]
        if self.storage_bytes>=w.numel()*4:
            self._dense=w.clone();self.parts=[];self.storage_bytes=w.numel()*4;self.counts={32:self.o}
    def apply(self,x):
        import torch
        if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or x.shape[1]!=self.n or not x.numel() or x.shape[0]*self.n*self.o>200000000:raise ValueError('invalid mixed input')
        if torch.is_autocast_enabled('cpu') or torch.get_float32_matmul_precision()!=self._precision:raise ValueError('precision policy changed; recalibrate')
        if self._dense is not None:return x@self._dense.T
        y=torch.empty((x.shape[0],self.o),dtype=torch.float32)
        for bits,ids,v,s in self.parts:
            if bits==4:
                a=torch.stack((v&15,v>>4),dim=-1).reshape(len(ids),-1)[:,:self.n].to(torch.int16);a=torch.where(a>=8,a-16,a);w=a.float()*s[:,None]
            elif bits in (8,16):w=v.float()*s[:,None]
            else:w=v
            y[:,ids]=x@w.T
        return y
