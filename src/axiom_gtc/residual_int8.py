"""Opt-in residual-corrected INT8 activation execution.

Two signed INT8 activation terms share one integer GEMM. Admission bounds
real-arithmetic residual relative to reconstructed weights, not the original
model; FP rounding is not formally certified. Unsupported routes fall back.
"""
import math
import ctypes as C
from .packed_prefill import PackedPrefill

def _signed_rows(bits,v,n):
    import torch
    if bits==8:return v
    if bits!=4:raise ValueError('quantized row bits')
    a=torch.stack((v&15,v>>4),dim=-1).reshape(len(v),-1)[:,:n]
    return (a^8).to(torch.int8).sub_(8).contiguous()


def prepare_residual(x):
    import torch
    if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or not x.numel() or x.shape[0]>1024 or x.shape[1]>65536 or not torch.isfinite(x).all().item() or x.abs().max().item()>1e20:return None
    def quant(t):
        s=(t.abs().amax(1,keepdim=True)/127).clamp_min(1e-30)
        q=(t/s).round().clamp(-127,127).to(torch.int8)
        return q,s
    q0,s0=quant(x);q1,s1=quant(x-q0.float()*s0)
    error=float((x.double()-q0.double()*s0.double()-q1.double()*s1.double()).abs().max())
    return torch.cat((q0,q1),dim=0).contiguous(),s0,s1,error

class ResidualInt8:
    def __init__(self,plan,library,*,activation_atol=.02,min_rows=4,workspace=None,backend='native'):
        import torch
        if not math.isfinite(activation_atol) or activation_atol<0 or type(min_rows) is not int or not 1<=min_rows<=64:raise ValueError('INT8 activation policy')
        if backend not in ('native','torch','amx'):raise ValueError('integer backend')
        self.plan=plan;self.atol=activation_atol;self.min_rows=min_rows;self.backend=backend
        self._lib=C.CDLL(str(library));self._dot=self._lib.gtc_amx_residual_int8_f32 if backend=='amx' else self._lib.gtc_residual_int8_f32
        self._dispatch=self._lib.gtc_integer_dispatch;self._dispatch.argtypes=[];self._dispatch.restype=C.c_int
        self.native_isa={0:'scalar',1:'avx2',2:'avx512vnni'}[self._dispatch()]
        self._amx=self._lib.gtc_amx_available;self._amx.argtypes=[];self._amx.restype=C.c_int
        self._dot.argtypes=[C.c_void_p]*7+[C.c_size_t]*11+[C.c_int];self._dot.restype=C.c_int
        self.fallback=PackedPrefill(plan,library,workspace=workspace)
        self._l1=0.
        for bits,ids,v,s in plan.parts:
            if bits in (16,32):continue
            q=_signed_rows(bits,v,plan.n)
            l1=q.to(torch.int16).abs().sum(1).double()*s.double()
            self._l1=max(self._l1,float(l1.max()))
    def apply_with_report(self,x):return self._run(x,None)
    def _run(self,x,prepared):
        import torch
        p=self.plan
        def fallback(reason,bound=None):
            return self.fallback.apply(x),{'route':'packed_fp32_activation','reason':reason,'real_residual_bound':bound}
        if (not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or x.shape[1]!=p.n or not self.min_rows<=x.shape[0]<=1024 or p.n>65536 or x.shape[0]*p.n*p.o>200000000 or p._dense is not None or p._precision!='highest' or torch.get_float32_matmul_precision()!=p._precision or torch.is_autocast_enabled('cpu') or (self.backend=='torch' and not hasattr(torch,'_int_mm'))):
            return fallback('input_or_backend')
        if not any(bits in (4,8) for bits,_,_,_ in p.parts):return fallback('no_int8_or_int4_rows')
        if self.backend=='amx' and not self._amx():return fallback('amx_unavailable')
        if not math.isfinite(self._l1):return fallback('nonfinite_weight_bound')
        if prepared is None:prepared=prepare_residual(x)
        if prepared is None:return fallback('activation_range')
        q,s0,s1,error=prepared
        bound=error*self._l1
        if not math.isfinite(bound) or bound>self.atol:return fallback('residual_budget',bound)
        y=torch.empty((x.shape[0],p.o),dtype=torch.float32)
        try:
            for bits,ids,v,s in p.parts:
                if bits==32:y[:,ids]=x@v.T;continue
                if bits==16:
                    for i in range(0,len(ids),max(1,524288//p.n)):
                        j=min(len(ids),i+max(1,524288//p.n));y[:,ids[i:j]]=x@(v[i:j].float()*s[i:j,None]).T
                    continue
                if self.backend=='torch':
                    w=_signed_rows(bits,v,p.n)
                    a,b=torch._int_mm(q,w.T.contiguous()).float().chunk(2,dim=0)
                    y[:,ids]=(a*s0+b*s1)*s[None,:]
                else:
                    k=len(ids);stride=(p.n+1)//2 if bits==4 else p.n
                    if bits not in (4,8) or ids.device.type!='cpu' or ids.dtype!=torch.int64 or ids.shape!=(k,) or not ids.is_contiguous() or v.device.type!='cpu' or v.dtype!=(torch.uint8 if bits==4 else torch.int8) or v.shape!=(k,stride) or not v.is_contiguous() or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(k,) or not s.is_contiguous():raise ValueError('packed metadata')
                    if self._dot(q.data_ptr(),s0.data_ptr(),s1.data_ptr(),v.data_ptr(),s.data_ptr(),ids.data_ptr(),y.data_ptr(),x.shape[0],p.n,k,p.o,q.numel(),s0.numel(),s1.numel(),v.numel(),s.numel(),ids.numel(),y.numel(),bits):return fallback('native_integer_rejected',bound)
        except (RuntimeError,NotImplementedError,AttributeError):
            return fallback('integer_backend_rejected',bound)
        if not torch.isfinite(y).all().item():return fallback('nonfinite_output',bound)
        return y,{'route':'residual_int8','reason':None,'real_residual_bound':bound,'backend':self.backend,'isa':self.native_isa if self.backend=='native' else 'amx_int8' if self.backend=='amx' else None}
    def apply(self,x):return self.apply_with_report(x)[0]
