"""Device-aware operator interface; Torch remains the general backend."""
from threading import RLock

class HybridOperators:
    def __init__(self,library=None):self.library=library
    def linear(self,x,w,bias=None):
        import torch
        return torch.nn.functional.linear(x,w,bias)
    def convolution(self,x,w,bias=None,*,stride=1,padding=0,dilation=1,groups=1,native=False):
        import torch
        if type(native) is not bool:raise TypeError('native must be bool')
        if not native:
            if x.ndim not in (3,4,5):raise ValueError('convolution dimensions')
            return getattr(torch.nn.functional,f'conv{x.ndim-2}d')(x,w,bias,stride,padding,dilation,groups)
        if self.library is None or any(t.device.type!='cpu' or t.dtype!=torch.float64 for t in (x,w)):raise ValueError('native convolution requires CPU FP64 and library')
        if bias is not None and (not isinstance(bias,torch.Tensor) or bias.device!=x.device or bias.dtype!=x.dtype or bias.shape!=(w.shape[0],)):raise ValueError('invalid native bias')
        from .neural_training import ConvTrainingCPU
        from torch.autograd.function import once_differentiable
        backend=ConvTrainingCPU(self.library)
        def immutable(v):return v if type(v) is int else tuple(v)
        kw=dict(stride=immutable(stride),padding=immutable(padding),dilation=immutable(dilation),groups=groups)
        class Conv(torch.autograd.Function):
            @staticmethod
            def forward(ctx,a,b):
                ctx.save_for_backward(a,b);return torch.from_numpy(backend.run(a.detach().numpy(),b.detach().numpy(),**kw))
            @staticmethod
            @once_differentiable
            def backward(ctx,dy):
                a,b=ctx.saved_tensors;return tuple(torch.from_numpy(t) for t in backend.run(a.detach().numpy(),b.detach().numpy(),dy=dy.detach().numpy(),**kw))
        y=Conv.apply(x,w)
        return y if bias is None else y+bias.reshape(1,-1,*([1]*(x.ndim-2)))
    def attention(self,q,k,v,*,causal=False,native=False):
        from .hybrid_neural import hybrid_attention
        from .neural_parity import AttentionCPU
        if type(native) is not bool or (native and self.library is None):raise ValueError('native attention requires library')
        return hybrid_attention(q,k,v,causal=causal,native=AttentionCPU(self.library) if native else None)


def weighted_gradient_mean(local_sum,examples,group=None):
    """One contiguous FP64 gradient sum; all ranks must participate.

    Gloo CPU or NCCL device tensors. Collective shape/count preflight.
    Caller owns process group, parameter order and optimizer semantics.
    """
    import torch
    import torch.distributed as dist
    if not dist.is_initialized():raise ValueError('initialize process group first')
    device=torch.device('cuda',torch.cuda.current_device()) if dist.get_backend(group)=='nccl' else torch.device('cpu')
    valid=isinstance(local_sum,torch.Tensor) and local_sum.device==device and local_sum.dtype==torch.float64 and local_sum.ndim==1 and 0<local_sum.numel()<=10000000 and type(examples) is int and 0<examples<=1000000000
    info=torch.tensor([int(valid),local_sum.numel() if valid else 0,examples if valid else 0],device=device,dtype=torch.int64)
    allinfo=[torch.empty_like(info) for _ in range(dist.get_world_size(group))];dist.all_gather(allinfo,info,group=group)
    records=torch.stack(allinfo).cpu().tolist()
    if any(not v or n!=records[0][1] for v,n,c in records):raise ValueError('collective shape/count rejection')
    y=local_sum.detach().contiguous().clone();dist.all_reduce(y,group=group)
    return y/sum(c for v,n,c in records)


class CudaPacked4:
    """Explicit synchronous native CUDA prototype adapter, optional WMMA route."""
    def __init__(self,library,w,*,tensor_core=False):
        import ctypes as C
        import torch
        from .neural_backend import pack_int4
        if not isinstance(w,torch.Tensor) or w.device.type!='cuda' or w.dtype!=torch.int8 or w.ndim!=2 or not w.numel() or w.shape[1]>65536 or w.numel()>10000000:raise ValueError('require bounded CUDA int4 weights')
        if type(tensor_core) is not bool or (tensor_core and (w.shape[1]>8192 or torch.cuda.get_device_capability(w.device)[0]<8)):raise ValueError('tensor core route requires Ampere+ and <=8192 features')
        self.o,self.n=w.shape;self.device=w.device;self._w=torch.from_numpy(pack_int4(w.cpu().numpy())).to(w.device);self.lib=C.CDLL(str(library));self.fn=self.lib.gtc_cuda_tensor_packed4 if tensor_core else self.lib.gtc_cuda_packed4;self.fn.argtypes=[C.c_void_p]*3+[C.c_size_t]*6+[C.c_int,C.c_void_p];self.fn.restype=C.c_int;self._lock=RLock();torch.cuda.current_stream(self.device).synchronize()
    def apply(self,x,*,zero_point=0):
        import torch
        if not isinstance(x,torch.Tensor) or x.device!=self.device or x.dtype!=torch.int8 or x.ndim!=2 or x.shape[1]!=self.n or not x.shape[0] or max(x.numel(),x.shape[0]*self.o)>10000000 or x.shape[0]*self.n*self.o>200000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('CUDA input budget')
        with self._lock,torch.cuda.device(self.device):
            x=x.contiguous();y=torch.empty((x.shape[0],self.o),device=self.device,dtype=torch.int64);stream=torch.cuda.current_stream(self.device)
            if self.fn(x.data_ptr(),self._w.data_ptr(),y.data_ptr(),x.shape[0],self.n,self.o,x.numel(),self._w.numel(),y.numel(),zero_point,stream.cuda_stream):raise ValueError('CUDA launch rejected')
            stream.synchronize();return y

class CudaInt8(CudaPacked4):
    """Chunked INT8 tensor-core path, same checked synchronous ABI."""
    def __init__(self,library,w):
        import ctypes as C
        import torch
        if not isinstance(w,torch.Tensor) or w.device.type!='cuda' or w.dtype!=torch.int8 or w.ndim!=2 or not w.numel() or w.shape[1]>65536 or w.numel()>10000000 or torch.cuda.get_device_capability(w.device)[0]<8:raise ValueError('bounded Ampere+ CUDA INT8 weights required')
        self.o,self.n=w.shape;self.device=w.device;self._w=w.detach().contiguous().clone()
        self.lib=C.CDLL(str(library));self.fn=self.lib.gtc_cuda_tensor_int8;self.fn.argtypes=[C.c_void_p]*3+[C.c_size_t]*6+[C.c_int,C.c_void_p];self.fn.restype=C.c_int;self._lock=RLock();torch.cuda.current_stream(self.device).synchronize()
