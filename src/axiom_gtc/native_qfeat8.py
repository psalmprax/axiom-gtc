"""Opt-in native differentiable implementation of the existing RY/CNOT block."""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import numpy as np
from .quantum_next_token import QuantumFeatures,QUBITS,ANGLES,FEATURES

NATIVE_LIBRARY=Path(__file__).resolve().parents[2]/"native/qfeat8/bin/linux-x86_64/libqfeat8.so"
NATIVE_SHA256="80b7ba2c94a9ab4f280ac4a311233493f33ae14659bca55d7cc33b3b3199615d"
_D=C.POINTER(C.c_double)

@lru_cache(maxsize=1)
def _load():
    if platform.system()!="Linux" or platform.machine()!="x86_64":raise RuntimeError("native qfeat8 requires Linux x86_64")
    if not NATIVE_LIBRARY.is_file() or hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:
        raise RuntimeError("native qfeat8 artifact absent or mismatched")
    lib=C.CDLL(str(NATIVE_LIBRARY));lib.qfeat8_abi.argtypes=[];lib.qfeat8_abi.restype=C.c_uint
    if lib.qfeat8_abi()!=1:raise RuntimeError("native qfeat8 ABI mismatch")
    lib.qfeat8_forward.argtypes=[C.c_size_t,_D,_D,_D];lib.qfeat8_forward.restype=C.c_int
    lib.qfeat8_backward.argtypes=[C.c_size_t,_D,_D,_D,_D,_D];lib.qfeat8_backward.restype=C.c_int
    return lib

def _ptr(x):return x.ctypes.data_as(_D)

class NativeQuantumFeatures(QuantumFeatures):
    """Same ideal feature function, returns input and parameter derivatives.

    Classical numeric CPU path, no quantum hardware or physical gradients.
    Readout noise remains the existing independent attenuation proxy.
    """
    def features(self,x,theta,readout_noise=0.):
        x,theta=self._domain(x,theta)
        if not isinstance(readout_noise,(int,float)) or not np.isfinite(readout_noise) or not 0<=readout_noise<=.5:raise ValueError("readout noise range")
        x=np.ascontiguousarray(x,dtype=np.float64);theta=np.ascontiguousarray(theta,dtype=np.float64)
        out=np.empty((len(x),FEATURES),dtype=np.float64)
        if _load().qfeat8_forward(len(x),_ptr(x),_ptr(theta),_ptr(out)):raise ValueError("native qfeat8 domain")
        if readout_noise:
            attenuation=1-2*readout_noise;out[:,:QUBITS]*=attenuation;out[:,QUBITS:2*QUBITS-1]*=attenuation**2;out[:,2*QUBITS-1:]*=attenuation
        return out

    def joint_gradient(self,x,theta,upstream):
        x,theta=self._domain(x,theta)
        x=np.ascontiguousarray(x,dtype=np.float64);theta=np.ascontiguousarray(theta,dtype=np.float64)
        upstream=np.ascontiguousarray(upstream,dtype=np.float64)
        if upstream.shape!=(len(x),FEATURES) or not np.isfinite(upstream).all():raise ValueError("upstream shape")
        dx=np.empty_like(x);dt=np.empty_like(theta)
        if _load().qfeat8_backward(len(x),_ptr(x),_ptr(theta),_ptr(upstream),_ptr(dx),_ptr(dt)):
            raise ValueError("native qfeat8 gradient domain")
        return dx,dt

    def shift_gradient(self,x,theta,upstream):
        return self.joint_gradient(x,theta,upstream)[1]
