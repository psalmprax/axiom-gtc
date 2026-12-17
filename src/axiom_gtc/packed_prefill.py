"""Memory-bounded packed prefill: unpack tiles then use optimized FP32 GEMM.

No additional activation quantization. No permanently expanded weight matrix.
The output may differ from the packed dot kernel by floating reduction order.
"""
import ctypes as C
from threading import RLock
from .packed_tiled import PackedTiled

class PrefillWorkspace:
    def __init__(self):self.lock=RLock();self.scratch=None
    def acquire(self,rows,n):
        import torch
        size=rows*n
        if self.scratch is None or self.scratch.numel()<size:self.scratch=torch.empty(size,dtype=torch.float32)
        return self.scratch[:size].view(rows,n)
    @property
    def bytes(self):return 0 if self.scratch is None else self.scratch.numel()*4

class PackedPrefill:
    def __init__(self,plan,library,*,scratch_bytes=2097152,min_rows=4,workspace=None):
        import torch
        if type(scratch_bytes) is not int or not 4*plan.n<=scratch_bytes<=16777216 or type(min_rows) is not int or not 2<=min_rows<=64:raise ValueError('prefill workspace budget')
        self.plan=plan;self.min_rows=min_rows;self.tile_rows=min(plan.o,scratch_bytes//(4*plan.n))
        if workspace is not None and type(workspace) is not PrefillWorkspace:raise ValueError('workspace type')
        self._workspace=PrefillWorkspace() if workspace is None else workspace;self._tiled=PackedTiled(plan,library)
        self._lib=C.CDLL(str(library));self._fn=self._lib.gtc_unpack_scaled_f32
        self._fn.argtypes=[C.c_void_p]*3+[C.c_size_t]*5+[C.c_int];self._fn.restype=C.c_int
    @property
    def workspace_bytes(self):return self._workspace.bytes
    def apply(self,x):
        import torch
        p=self.plan
        if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim!=2 or x.requires_grad or x.shape[1]!=p.n or not self.min_rows<=x.shape[0]<=1024 or x.shape[0]*p.n*p.o>200000000 or p._dense is not None or p._precision!='highest' or torch.get_float32_matmul_precision()!=p._precision or torch.is_autocast_enabled('cpu') or not torch.isfinite(x).all().item():return self._tiled.apply(x)
        y=torch.empty((x.shape[0],p.o),dtype=torch.float32)
        with self._workspace.lock:
            scratch=self._workspace.acquire(self.tile_rows,p.n)
            for bits,ids,v,s in p.parts:
                if bits==32:y[:,ids]=x@v.T;continue
                if bits not in (4,8,16):raise ValueError('packed bits')
                k=len(ids);stride=(p.n+1)//2 if bits==4 else p.n
                if v.device.type!='cpu' or v.dtype!=(torch.uint8 if bits==4 else torch.int16 if bits==16 else torch.int8) or v.shape!=(k,stride) or not v.is_contiguous() or s.device.type!='cpu' or s.dtype!=torch.float32 or s.shape!=(k,) or not s.is_contiguous():raise ValueError('packed storage')
                for i in range(0,k,self.tile_rows):
                    j=min(i+self.tile_rows,k);w=v[i:j];sc=s[i:j];z=scratch[:j-i]
                    if bits==16:
                        z.copy_(w);z.mul_(sc[:,None])
                    elif self._fn(w.data_ptr(),sc.data_ptr(),z.data_ptr(),p.n,j-i,w.numel(),sc.numel(),z.numel(),bits):raise ValueError('native unpack rejected')
                    y[:,ids[i:j]]=x@z.T
        return y
