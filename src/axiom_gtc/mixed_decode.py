"""Opt-in single-row packed floating-weight CPU execution."""
import ctypes as C

class NativeMixedDecode:
    """Use a MixedLinear plan without expanding packed weights on single rows.

    Floating reductions may differ from torch matmul. Multi-row and non-finite
    inputs use the original plan; caller must validate accuracy for its workload.
    """
    def __init__(self,plan,library):
        self.plan=plan
        self._lib=C.CDLL(str(library));self._dot=self._lib.gtc_mixed_decode_f32
        self._dot.argtypes=[C.c_void_p]*4+[C.c_size_t]*6+[C.c_int]
        self._dot.restype=C.c_int

    def apply(self,x):
        import torch
        p=self.plan
        if (not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or x.shape!=(1,p.n) or p._dense is not None or p._precision!='highest' or torch.get_float32_matmul_precision()!=p._precision or torch.is_autocast_enabled('cpu') or not torch.isfinite(x).all().item()):
            return p.apply(x)
        x=x.contiguous();y=torch.empty((1,p.o),dtype=torch.float32)
        for bits,ids,v,s in p.parts:
            if bits==32:z=x@v.T
            else:
                if bits not in (4,8):raise ValueError('invalid packed bit width')
                stride=(p.n+1)//2 if bits==4 else p.n
                dtype=torch.uint8 if bits==4 else torch.int8
                if (not isinstance(v,torch.Tensor) or v.device.type!='cpu' or v.dtype!=dtype or v.shape!=(len(ids),stride) or not v.is_contiguous() or not isinstance(s,torch.Tensor) or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(len(ids),) or not s.is_contiguous()):
                    raise ValueError('invalid packed tensor storage')
                z=torch.empty((1,len(ids)),dtype=torch.float32)
                if self._dot(x.data_ptr(),v.data_ptr(),s.data_ptr(),z.data_ptr(),p.n,len(ids),x.numel(),v.numel(),s.numel(),z.numel(),bits):
                    raise ValueError('native packed decode rejected')
            y[:,ids]=z
        return y
