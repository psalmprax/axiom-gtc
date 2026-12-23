"""Measured per-shape CPU kernel admission and dispatch.

No speed or accuracy claim outside supplied calibration/holdout fixtures.
Persistent quantization has a logical payload budget, not an RSS bound.
"""
import math,statistics,time
from .packed_tiled import PackedTiled
from .packed_prefill import PackedPrefill
from .residual_int8 import ResidualInt8
from .persistent_quantized import PersistentQuantized
class KernelRouter:
    def __init__(self,plan,library,calibration,holdout,*,atol=.03,rtol=.03,extra_bytes=0,repeats=15):
        import torch
        if type(repeats) is not int or not 5<=repeats<=51 or not math.isfinite(atol) or not math.isfinite(rtol) or min(atol,rtol)<0 or type(extra_bytes) is not int or not 0<=extra_bytes<=16000000:raise ValueError('route budget')
        if any(not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=plan.n or not 1<=len(x)<=64 or x.requires_grad or not torch.isfinite(x).all().item() for x in (calibration,holdout)) or calibration.shape!=holdout.shape or torch.equal(calibration,holdout):raise ValueError('matched independent route fixtures required')
        self.plan=plan;self.shape=tuple(calibration.shape);self.threads=torch.get_num_threads();self.precision=torch.get_float32_matmul_precision();self.engine=torch.backends.quantized.engine
        self.fallback=PackedPrefill(plan,library);routes={'prefill':self.fallback,'tiled':PackedTiled(plan,library)}
        native=ResidualInt8(plan,library,min_rows=1,activation_atol=atol)
        routes['residual']=native
        amx=ResidualInt8(plan,library,min_rows=1,activation_atol=atol,backend='amx')
        if amx._amx():routes['amx']=amx
        if extra_bytes:
            p=PersistentQuantized(plan,library,calibration,holdout,atol=atol,rtol=rtol,max_extra_logical_bytes=extra_bytes)
            if p.admitted:routes['persistent']=p
        reports={};good={}
        a=plan.apply(calibration);b=plan.apply(holdout)
        for k,r in routes.items():
            yy=r.apply(calibration);err=(yy-a).abs();ok=torch.isfinite(yy).all().item() and (err<=atol+rtol*a.abs()).all().item()
            reports[k]={'calibration_max_error':float(err.max()),'admitted':bool(ok)}
            if ok:good[k]=r
        if not good:raise ValueError('no calibrated route')
        times={k:[] for k in good};keys=list(good)
        for fn in good.values():
            for _ in range(3):fn.apply(calibration)
        for i in range(repeats):
            for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                t=time.perf_counter_ns();good[k].apply(calibration);times[k].append(time.perf_counter_ns()-t)
        for k in keys:reports[k]['calibration_median_ns']=statistics.median(times[k])
        # Choose on calibration timings; independent admission may reject.
        selected=None
        for k in sorted(keys,key=lambda k:(reports[k]['calibration_median_ns'],k)):
            y=good[k].apply(holdout);err=(y-b).abs();ok=torch.isfinite(y).all().item() and (err<=atol+rtol*b.abs()).all().item()
            reports[k].update(holdout_max_error=float(err.max()),holdout_passed=bool(ok))
            if ok:selected=k;break
        self.selected=selected or 'prefill_fallback';self.route=good[selected] if selected else self.fallback
        self.report=dict(selected=self.selected,shape=self.shape,threads=self.threads,isa=native.native_isa,amx_available=bool(amx._amx()),candidates=reports,extra_logical_bytes=getattr(self.route,'extra_logical_bytes',0),general_accuracy_certified=False)
    def apply(self,x):
        import torch
        if not isinstance(x,torch.Tensor) or tuple(x.shape)!=self.shape or torch.get_num_threads()!=self.threads or torch.get_float32_matmul_precision()!=self.precision or torch.backends.quantized.engine!=self.engine:return self.fallback.apply(x)
        return self.route.apply(x)
