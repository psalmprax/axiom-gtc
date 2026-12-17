"""Optional registered native attention operator for PyTorch graph capture."""
from threading import RLock
from functools import lru_cache
_LOCK=RLock()
_OP=None

@lru_cache(maxsize=8)
def _backend(library):
    from .neural_parity import AttentionCPU
    return AttentionCPU(library)


def register_native_attention():
    """Register CPU FP64 forward/backward operators once per process.

    PyTorch owns dispatch, graph capture and first-order autograd. The
    library path is explicit and trusted; the ABI is not GPU-capable.
    """
    global _OP
    import torch
    with _LOCK:
        if _OP is not None:return _OP
        @torch.library.custom_op('axiom_gtc::attention64_backward',mutates_args=(),device_types='cpu')
        def backward(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,dy:torch.Tensor,library:str,causal:bool)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
            arrays=[x.detach().numpy() for x in (q,k,v,dy)]
            return tuple(torch.from_numpy(a) for a in _backend(library).backward(*arrays,causal=causal))
        @backward.register_fake
        def _(q,k,v,dy,library,causal):return torch.empty_like(q),torch.empty_like(k),torch.empty_like(v)
        @torch.library.custom_op('axiom_gtc::attention64',mutates_args=(),device_types='cpu')
        def forward(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,library:str,causal:bool)->torch.Tensor:
            return torch.from_numpy(_backend(library).forward(*(x.detach().numpy() for x in (q,k,v)),causal=causal))
        @forward.register_fake
        def _(q,k,v,library,causal):return q.new_empty((*q.shape[:3],v.shape[-1]))
        def setup_context(ctx,inputs,output):
            q,k,v,library,causal=inputs;ctx.save_for_backward(q,k,v);ctx.library=library;ctx.causal=causal
        def gradient(ctx,dy):
            q,k,v=ctx.saved_tensors
            return (*backward(q,k,v,dy,ctx.library,ctx.causal),None,None)
        forward.register_autograd(gradient,setup_context=setup_context)
        _OP=forward
        return _OP
