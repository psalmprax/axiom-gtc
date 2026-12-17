"""Bounded opt-in packed batch execution with reusable caller-owned scratch."""
import ctypes as C
from threading import RLock

class PackedBatch:
    def __init__(self,plan,library,*,max_rows=32):
        import torch
        if type(max_rows) is not int or not 1<=max_rows<=1024 or max_rows*plan.n*plan.o>200000000 or max_rows*plan.o>10000000:
            raise ValueError('workspace budget')
        self.plan=plan;self.max_rows=max_rows;self._lock=RLock()
        self._lib=C.CDLL(str(library));self._dot=self._lib.gtc_mixed_batch_f32
        self._dot.argtypes=[C.c_void_p]*4+[C.c_size_t]*7+[C.c_int];self._dot.restype=C.c_int
        self._scratch=torch.empty((max_rows,plan.o),dtype=torch.float32)
    @property
    def workspace_bytes(self):
        return self._scratch.numel()*self._scratch.element_size()
    def apply(self,x):
        import torch
        p=self.plan
        if (not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or x.shape[1]!=p.n or not 1<=x.shape[0]<=self.max_rows or p._dense is not None or p._precision!='highest' or torch.get_float32_matmul_precision()!=p._precision or torch.is_autocast_enabled('cpu') or not torch.isfinite(x).all().item()):
            return p.apply(x)
        x=x.contiguous();r=x.shape[0];y=torch.empty((r,p.o),dtype=torch.float32)
        with self._lock:
            for bits,ids,v,s in p.parts:
                k=len(ids)
                if bits==32:z=x@v.T
                else:
                    if bits not in (4,8):raise ValueError('packed bits')
                    stride=(p.n+1)//2 if bits==4 else p.n
                    dtype=torch.uint8 if bits==4 else torch.int8
                    if v.device.type!='cpu' or v.dtype!=dtype or v.shape!=(k,stride) or not v.is_contiguous() or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(k,) or not s.is_contiguous():raise ValueError('packed metadata')
                    z=self._scratch.view(-1)[:r*k].view(r,k)
                    if self._dot(x.data_ptr(),v.data_ptr(),s.data_ptr(),z.data_ptr(),r,p.n,k,x.numel(),v.numel(),s.numel(),z.numel(),bits):raise ValueError('packed batch rejected')
                y[:,ids]=z
        return y
