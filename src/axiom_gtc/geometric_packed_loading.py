"""Explicit materialize-on-load mode for packed checkpoints.

This exchanges resident memory back to dense FP32 for the original optimized
BLAS operator; storage compression remains only on disk. No hidden cache.
"""
import copy
import torch
from torch import nn
from .geometric_packed_linear import GeometricPackedLinear

def materialize_on_load(packed):
    m=copy.deepcopy(packed).eval()
    for name,q in list(m.named_modules()):
        if isinstance(q,GeometricPackedLinear):
            parent,leaf=name.rsplit(".",1)
            dense=nn.Linear(q.in_features,q.out_features,bias=q.bias is not None)
            with torch.no_grad():
                dense.weight.copy_(q.materialized_weight())
                if q.bias is not None:dense.bias.copy_(q.bias)
            setattr(m.get_submodule(parent),leaf,dense.eval())
    return m
