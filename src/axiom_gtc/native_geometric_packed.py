"""Optional native CPU inference of packed linear weights without dense decode."""
import copy
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import numpy as np
import torch
from torch import nn
from .geometric_packed_linear import GeometricPackedLinear

NATIVE_LIBRARY=Path(__file__).resolve().parents[2]/"native/geometric_packed/bin/linux-x86_64/libgeometric_packed.so"
NATIVE_SHA256="872603039eb17417ceb9d97ea2a1c2ba3548601af979b30f4f57a3f8636934af"
_FP=C.POINTER(C.c_float);_BP=C.POINTER(C.c_uint8)

@lru_cache(maxsize=1)
def _load():
    if platform.system()!="Linux" or platform.machine()!="x86_64":raise RuntimeError("native packed linear requires Linux x86_64")
    if not NATIVE_LIBRARY.is_file() or hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:raise RuntimeError("native packed artifact absent/mismatched")
    lib=C.CDLL(str(NATIVE_LIBRARY));lib.gpl_abi.argtypes=[];lib.gpl_abi.restype=C.c_uint
    if lib.gpl_abi()!=1:raise RuntimeError("native packed ABI mismatch")
    lib.gpl_forward.argtypes=[_FP,C.c_size_t,C.c_int,C.c_int,C.c_int,C.c_int,_BP,_FP,_FP,_FP,_FP]
    lib.gpl_forward.restype=C.c_int
    return lib

class NativeGeometricPackedLinear(GeometricPackedLinear):
    def __init__(self,source):
        if not isinstance(source,GeometricPackedLinear):raise ValueError("packed linear required")
        nn.Module.__init__(self)
        for k in ("in_features","out_features","bits","group_size","rotation","seed"):setattr(self,k,getattr(source,k))
        for k in ("packed","scales","bias","signs"):
            a=getattr(source,k);self.register_buffer(k,None if a is None else a.detach().contiguous().clone(),persistent=(k!="signs"))

    def forward(self,x):
        if torch.is_grad_enabled() or x.device.type!="cpu" or x.dtype!=torch.float32 or x.shape[-1]!=self.in_features:
            raise ValueError("native packed CPU FP32 inference only")
        data=np.ascontiguousarray(x.detach().numpy().reshape(-1,self.in_features),dtype=np.float32)
        out=np.empty((len(data),self.out_features),np.float32)
        p=self.packed.numpy();s=self.scales.numpy();b=None if self.bias is None else self.bias.numpy();signs=self.signs.numpy() if self.rotation else None
        status=_load().gpl_forward(data.ctypes.data_as(_FP),len(data),self.in_features,self.out_features,self.bits,self.group_size,p.ctypes.data_as(_BP),s.ctypes.data_as(_FP),None if b is None else b.ctypes.data_as(_FP),None if signs is None else signs.ctypes.data_as(_FP),out.ctypes.data_as(_FP))
        if status:raise ValueError("native packed linear domain")
        return torch.from_numpy(out).reshape(*x.shape[:-1],self.out_features)


def use_native_packed(model):
    m=copy.deepcopy(model).eval()
    for name,q in list(m.named_modules()):
        if isinstance(q,GeometricPackedLinear) and not isinstance(q,NativeGeometricPackedLinear):
            parent,leaf=name.rsplit(".",1);setattr(m.get_submodule(parent),leaf,NativeGeometricPackedLinear(q))
    return m
