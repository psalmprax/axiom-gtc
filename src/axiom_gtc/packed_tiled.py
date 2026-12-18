"""Opt-in direct scatter packed execution with tiled SIMD and fused epilogue."""
import ctypes as C

class PackedTiled:
    def __init__(self,plan,library):
        self.plan=plan;self._lib=C.CDLL(str(library));self._fn=self._lib.gtc_mixed_tiled_f32
        self._fn.argtypes=[C.c_void_p]*6+[C.c_size_t]*10+[C.c_int]*2;self._fn.restype=C.c_int
    def apply(self,x,*,bias=None,relu=False):
        import torch
        p=self.plan
        if type(relu) is not bool or bias is not None and (not isinstance(bias,torch.Tensor) or bias.device.type!='cpu' or bias.dtype!=torch.float32 or bias.shape!=(p.o,) or bias.requires_grad):raise ValueError('invalid fused epilogue')
        def finish(y):
            if bias is not None:y=y+bias
            return y.relu() if relu else y
        if (not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or x.shape[1]!=p.n or not 1<=x.shape[0]<=1024 or x.shape[0]*p.n*p.o>200000000 or p._dense is not None or p._precision!='highest' or torch.get_float32_matmul_precision()!=p._precision or torch.is_autocast_enabled('cpu') or not torch.isfinite(x).all().item()):
            return finish(p.apply(x))
        x=x.contiguous();r=x.shape[0];y=torch.empty((r,p.o),dtype=torch.float32)
        b=None if bias is None else bias.contiguous()
        for bits,ids,v,s in p.parts:
            k=len(ids)
            if bits in (16,32):
                # INT16 fallback is tiled, not a persistent dense expansion.
                if bits==16:
                    for i in range(0,k,max(1,524288//p.n)):
                        j=min(k,i+max(1,524288//p.n));z=x@(v[i:j].float()*s[i:j,None]).T
                        if b is not None:z=z+b[ids[i:j]]
                        y[:,ids[i:j]]=z.relu() if relu else z
                    continue
                z=x@v.T
                if b is not None:z=z+b[ids]
                y[:,ids]=z.relu() if relu else z
            else:
                if bits not in (4,8):raise ValueError('packed bits')
                stride=(p.n+1)//2 if bits==4 else p.n
                dtype=torch.uint8 if bits==4 else torch.int8
                if ids.device.type!='cpu' or ids.dtype!=torch.int64 or ids.shape!=(k,) or not ids.is_contiguous() or v.device.type!='cpu' or v.dtype!=dtype or v.shape!=(k,stride) or not v.is_contiguous() or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(k,) or not s.is_contiguous():raise ValueError('packed metadata')
                if self._fn(x.data_ptr(),v.data_ptr(),s.data_ptr(),ids.data_ptr(),None if b is None else b.data_ptr(),y.data_ptr(),r,p.n,k,p.o,x.numel(),v.numel(),s.numel(),ids.numel(),0 if b is None else b.numel(),y.numel(),bits,int(relu)):raise ValueError('tiled packed execution rejected')
        return y
