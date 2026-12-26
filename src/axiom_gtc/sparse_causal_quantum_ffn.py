"""Experimental causal anchor-reused quantum residual with shared compact FFN."""
import torch
from torch import nn
from torch.nn import functional as F
from .hybrid_quantum_transformer import HybridQuantumTransformer,MODEL_DIM
from .native_torch_quantum_features import NativeTorchQuantumFeatures

class SparseCausalQuantumFFN(nn.Module):
    """Use one quantum evaluation per four tokens; its output is reused causally.

    Local GELU and the quantum branch share the d->8 projection and 8->d
    readout. Quantum output depends only on the latest anchor's causal hidden
    state; no future token enters prior positions.
    """
    def __init__(self,d,spacing=4):
        super().__init__()
        if type(spacing) is not int or not 1<=spacing<=24:raise ValueError("anchor spacing")
        self.spacing=spacing;self.input=nn.Linear(d,8);self.circuit=NativeTorchQuantumFeatures();self.qout=nn.Linear(23,8);self.output=nn.Linear(8,d)
    def forward(self,x):
        raw=self.input(x);local=F.gelu(raw)
        b,t,_=raw.shape
        anchors=torch.tanh(raw[:,::self.spacing,:]).reshape(-1,8)
        f=self.qout(self.circuit(anchors)).reshape(b,-1,8)
        recent=torch.arange(t,device=x.device)//self.spacing
        return self.output(local+f[:,recent,:])

def sparse_quantum_transformer(mode):
    m=HybridQuantumTransformer(mode)
    if mode=="hybrid":m.block2.ffn=SparseCausalQuantumFFN(MODEL_DIM,4)
    elif mode=="classical":m.block2.ffn=nn.Sequential(nn.Linear(MODEL_DIM,11),nn.GELU(),nn.Linear(11,MODEL_DIM))
    else:raise ValueError("mode")
    return m
