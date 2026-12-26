"""Optional native in-place real logical RY/CNOT kernels."""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import numpy as np
from .native_real_css_sector import NativeRealCSSSector

NATIVE_LIBRARY=Path(__file__).resolve().parents[2]/"native/cssrealgates/bin/linux-x86_64/libcssrealgates.so"
NATIVE_SHA256="1134e17c0bd06f2c88a40223985d1022457f181f2dc9abf5cddffb4c8065884f"
VP=C.c_void_p
@lru_cache(maxsize=1)
def _load():
    if platform.system()!="Linux" or platform.machine()!="x86_64":raise RuntimeError("native real gates require Linux x86_64")
    if not NATIVE_LIBRARY.is_file() or hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:raise RuntimeError("native real gate binary absent/mismatched")
    lib=C.CDLL(str(NATIVE_LIBRARY));lib.cssrealgates_abi.argtypes=[];lib.cssrealgates_abi.restype=C.c_uint
    if lib.cssrealgates_abi()!=1:raise RuntimeError("native real gate ABI")
    lib.cssrealgates_ry.argtypes=[VP,C.c_size_t,C.c_size_t,C.c_uint,VP,C.c_size_t];lib.cssrealgates_ry.restype=C.c_int
    lib.cssrealgates_cnot.argtypes=[VP,C.c_size_t,C.c_size_t,C.c_uint,C.c_uint];lib.cssrealgates_cnot.restype=C.c_int
    return lib

class NativeRealGateCSSSector(NativeRealCSSSector):
    """In-place real gates; complex promoted state uses existing reference."""
    def ry(self,angle,site):
        if not self.preserves_real:return super().ry(angle,site)
        if type(site) is not int or site not in self.active:raise ValueError("inactive RY site")
        raw=np.asarray(angle)
        if raw.dtype.kind not in "iuf":raise ValueError("real RY angle required")
        a=np.asarray(raw,dtype=np.float64)
        if a.shape not in ((),(self.rows,)) or not np.isfinite(a).all():raise ValueError("RY angle domain")
        a=np.ascontiguousarray(a.reshape(-1))
        self.canonicalize()
        if _load().cssrealgates_ry(self.state.ctypes.data,self.rows,self.state.shape[1],self.active.index(site),a.ctypes.data,len(a)):raise ValueError("native RY domain")
        return self

    def cnot(self,control,target):
        if not self.preserves_real:return super().cnot(control,target)
        if type(control) is not int or type(target) is not int or control==target or control not in self.active or target not in self.active:raise ValueError("inactive/invalid CNOT sites")
        self.canonicalize()
        if _load().cssrealgates_cnot(self.state.ctypes.data,self.rows,self.state.shape[1],self.active.index(control),self.active.index(target)):raise ValueError("native CNOT domain")
        return self
