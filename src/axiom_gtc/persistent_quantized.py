"""Optional persistent backend-prepacked quantized projection.

Torch's optimized dynamic INT8 backend can amortize packing across calls.
INT4 expands to INT8 for prepacking, so this is a speed/memory tradeoff.
Admission is empirical on separate calibration and admission activations;
it is not a global accuracy or IEEE arithmetic certificate.
"""
import math
from .packed_prefill import PackedPrefill
from .residual_int8 import _signed_rows
class PersistentQuantized:
    def __init__(self,plan,library,calibration,admission,*,atol=.03,rtol=.03,max_extra_logical_bytes=4000000):
        import torch
        if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol,rtol)<0 or type(max_extra_logical_bytes) is not int or not 0<=max_extra_logical_bytes<=16000000:raise ValueError('prepack policy')
        self.plan=plan;self.fallback=PackedPrefill(plan,library);self.parts=[];self.admitted=False;self.reason='unsupported';self.extra_logical_bytes=0;self.engine=torch.backends.quantized.engine
        if any(bits==16 for bits,_,_,_ in plan.parts):self.reason='int16_fallback';return
        if plan._dense is not None or self.engine not in ('x86','fbgemm','onednn','qnnpack'):return
        for x in (calibration,admission):
            if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=plan.n or not 1<=len(x)<=64 or x.requires_grad or not torch.isfinite(x).all().item():raise ValueError('prepack calibration')
        for bits,ids,v,s in plan.parts:
            if bits!=32:self.extra_logical_bytes+=len(ids)*plan.n+len(ids)*16
        if self.extra_logical_bytes>max_extra_logical_bytes:self.reason='memory_budget';return
        try:
            for bits,ids,v,s in plan.parts:
                if bits==32:self.parts.append((bits,ids,v));continue
                q=_signed_rows(bits,v,plan.n)
                qw=torch._make_per_channel_quantized_tensor(q,s.double(),torch.zeros(len(ids),dtype=torch.int64),0)
                op=torch.ops.quantized.linear_prepack(qw,None)
                self.parts.append((bits,ids,op))
            worst=0.
            for x in (calibration,admission):
                ref=plan.apply(x);y=self._apply(x);err=(y-ref).abs()
                if not torch.isfinite(y).all().item() or (err>atol+rtol*ref.abs()).any().item():
                    self.parts=[];self.reason='accuracy_budget';return
                worst=max(worst,float(err.max()))
            self.admission_max_error=worst;self.admitted=True;self.reason='admitted'
        except (RuntimeError,NotImplementedError,AttributeError):
            self.parts=[];self.reason='backend_rejected'
    def _apply(self,x):
        import torch
        y=torch.empty((len(x),self.plan.o),dtype=torch.float32)
        for bits,ids,v in self.parts:
            z=x@v.T if bits==32 else torch.ops.quantized.linear_dynamic(x,v,False)
            y[:,ids]=z
        return y
    def apply(self,x):
        import torch
        p=self.plan
        if not self.admitted or torch.backends.quantized.engine!=self.engine or not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=p.n or x.requires_grad or not 1<=len(x)<=1024 or len(x)*p.n*p.o>200000000 or torch.get_float32_matmul_precision()!=p._precision or torch.is_autocast_enabled('cpu') or not torch.isfinite(x).all().item():return self.fallback.apply(x)
        try:
            y=self._apply(x)
            return y if torch.isfinite(y).all().item() else self.fallback.apply(x)
        except (RuntimeError,NotImplementedError):return self.fallback.apply(x)
    def report(self):
        return dict(admitted=self.admitted,reason=self.reason,engine=self.engine,extra_logical_bytes=self.extra_logical_bytes,admission_max_error=getattr(self,'admission_max_error',None),backend_overhead_measured=False)
