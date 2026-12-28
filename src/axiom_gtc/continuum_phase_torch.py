"""Optional PyTorch autograd integration for full causal model training."""
import numpy as np
import torch
from torch import nn
from .continuum_phase_features import ContinuumPhaseFeatures, ClassicalTrigFeatures, WideContinuumPhaseFeatures, OBS
from .analytic_pauli_trie import AnalyticTrie
from .hybrid_quantum_transformer import HybridQuantumTransformer


class _ExactFeatureFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,theta,engine):
        if x.device.type!='cpu' or theta.device.type!='cpu' or x.dtype not in (torch.float32,torch.float64) or theta.dtype!=x.dtype:
            raise ValueError("CPU FP32/64 feature tensors required")
        ctx.save_for_backward(x,theta);ctx.engine=engine
        y=engine.features(x.detach().numpy(),theta.detach().numpy())
        return torch.as_tensor(y,dtype=x.dtype)

    @staticmethod
    def backward(ctx,upstream):
        x,theta=ctx.saved_tensors
        dx,dt=ctx.engine.joint_gradient(x.detach().numpy(),theta.detach().numpy(),upstream.detach().numpy())
        return torch.as_tensor(dx,dtype=x.dtype),torch.as_tensor(dt,dtype=theta.dtype),None


class TorchContinuumCircuit(nn.Module):
    def __init__(self,mode='phase',*,library=None,observables=OBS):
        super().__init__()
        self.theta=nn.Parameter(torch.randn(16)*.2)
        if mode=='ry':self.engine=AnalyticTrie()
        elif mode=='wide-phase':self.engine=WideContinuumPhaseFeatures(library=library)
        elif mode=='classical-trig':self.engine=ClassicalTrigFeatures()
        elif mode in ('phase','phase-selected','product-selected','product-ablation'):
            self.engine=ContinuumPhaseFeatures(library=library,observables=observables,
                interference=mode not in ('product-selected','product-ablation'))
        else:raise ValueError("mode")
        if len(observables)!=23:raise ValueError("23 readouts required")

    def forward(self,x):
        return _ExactFeatureFunction.apply(x,self.theta,self.engine)


class TorchContinuumFFN(nn.Module):
    def __init__(self,mode='phase',*,library=None,observables=OBS):
        super().__init__();self.input=nn.Linear(32,8)
        self.circuit=TorchContinuumCircuit(mode,library=library,observables=observables)
        self.output=nn.Linear(23,32)

    def forward(self,x):
        u=torch.tanh(self.input(x)).reshape(-1,8)
        return self.output(self.circuit(u)).reshape_as(x)


def full_model(mode,*,library=None,observables=OBS):
    model=HybridQuantumTransformer('classical' if mode=='gelu' else 'hybrid')
    if mode!='gelu':model.block2.ffn=TorchContinuumFFN(mode,library=library,observables=observables)
    return model
