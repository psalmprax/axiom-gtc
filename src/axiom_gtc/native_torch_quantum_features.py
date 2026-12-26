"""Optional first-order PyTorch CPU autograd bridge to the native 8q block."""
from functools import lru_cache
import torch
from torch.autograd.function import once_differentiable
from .native_qfeat8 import NativeQuantumFeatures
from .hybrid_quantum_transformer import TorchQuantumFeatures

@lru_cache(maxsize=1)
def _engine():return NativeQuantumFeatures()

class NativeQFeatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,theta):
        if x.device.type!="cpu" or theta.device.type!="cpu" or x.dtype not in (torch.float32,torch.float64) or x.dtype!=theta.dtype:
            raise ValueError("native feature bridge requires CPU FP32 or FP64")
        ctx.save_for_backward(x,theta)
        out=_engine().features(x.detach().numpy(),theta.detach().numpy())
        return torch.from_numpy(out).to(dtype=x.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx,upstream):
        x,theta=ctx.saved_tensors
        dx,dt=_engine().joint_gradient(x.detach().numpy(),theta.detach().numpy(),upstream.detach().numpy())
        return torch.from_numpy(dx).to(dtype=x.dtype),torch.from_numpy(dt).to(dtype=theta.dtype)

class NativeTorchQuantumFeatures(TorchQuantumFeatures):
    """Same theta parameter and state_dict, opt-in native first-order forward."""
    def forward(self,x):
        self._domain(x)
        return NativeQFeatFunction.apply(x,self.theta)

def use_native_feature_backend(model):
    """Replace only the last hybrid circuit, keeping all weights and dtype."""
    if getattr(model,"mode",None)!="hybrid":raise ValueError("hybrid model required")
    old=model.block2.ffn.circuit
    if not isinstance(old,TorchQuantumFeatures) or old.theta.device.type!="cpu":raise ValueError("CPU Torch quantum circuit required")
    new=NativeTorchQuantumFeatures().to(dtype=old.theta.dtype,device=old.theta.device)
    new.load_state_dict(old.state_dict());new.train(old.training);model.block2.ffn.circuit=new
    return model
