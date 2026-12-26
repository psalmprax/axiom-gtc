"""Opt-in native exact full-quotient Z ML decoder with uint32 packed masks.

Compatible with the existing PackedZML consumer API; no existing decoder or
benchmark defaults changed. Native setup enumerates all weight <=4 patterns.
"""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import threading
import weakref
import numpy as np
from .multi_css_sector import MultiCSSCode
from .packed_z_ml import PackedZML

ROOT=Path(__file__).resolve().parents[2]
NATIVE_LIBRARY=ROOT/'native/zml32/bin/linux-x86_64/libzml32.so'
NATIVE_SHA256='b584744cfd8be96fd52a8cd0a232dede9edcf4487a123ad09591e172d7c004b9'
MAX_BATCH=1_000_000
U64=C.c_uint64
UP=C.POINTER(U64)


@lru_cache(maxsize=1)
def _load():
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise RuntimeError('native Z ML artifact requires Linux x86_64; use verified Python PackedZML on other targets')
    if not NATIVE_LIBRARY.is_file():raise RuntimeError('native Z ML artifact missing; build from repository with native/zml32/build.sh')
    if hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:raise RuntimeError('native Z ML artifact SHA-256 mismatch')
    lib=C.CDLL(str(NATIVE_LIBRARY));lib.zml32_abi.argtypes=[];lib.zml32_abi.restype=C.c_uint
    if lib.zml32_abi()!=1:raise RuntimeError('native Z ML ABI mismatch')
    lib.zml32_create.argtypes=[UP,C.c_uint,UP,C.c_uint];lib.zml32_create.restype=C.c_void_p
    lib.zml32_free.argtypes=[C.c_void_p];lib.zml32_free.restype=None
    for name in ('zml32_retained_table_bytes','zml32_context_bytes','zml32_patterns','zml32_syndromes','zml32_classes','zml32_setup_heap_payload_bytes'):
        f=getattr(lib,name);f.argtypes=[C.c_void_p];f.restype=C.c_size_t
    for name in ('zml32_failure_units','zml32_total_units'):
        f=getattr(lib,name);f.argtypes=[C.c_void_p];f.restype=U64
    lib.zml32_query.argtypes=[C.c_void_p,U64,UP];lib.zml32_query.restype=C.c_int
    lib.zml32_query_many.argtypes=[C.c_void_p,UP,UP,C.POINTER(C.c_ubyte),C.c_size_t];lib.zml32_query_many.restype=C.c_int
    lib.zml32_copy_table.argtypes=[C.c_void_p,UP,C.c_size_t];lib.zml32_copy_table.restype=C.c_int
    return lib


def _array(rows):return (U64*len(rows))(*rows)


class NativePackedZML(PackedZML):
    """Native exact PackedZML-compatible backend for bounded 64-data CSS geometry.

    Subclassing preserves the existing ParityPhysicalMLDecoder and
    NativeParityMLDecoder opt-in integration checks. Native state is owned by
    this wrapper; do not keep a C pointer or use after close. Table entries
    encode <=4 positions plus length, never a full-state data structure.
    """
    def __init__(self,code):
        if not isinstance(code,MultiCSSCode) or code.n!=64 or not 1<=len(code.sx)<=20:raise ValueError('64-data code and bounded X-check width required')
        lib=_load();handle=lib.zml32_create(_array(code.sx),len(code.sx),_array(code.lx),code.k)
        if not handle:raise ValueError('native Z ML code/setup rejected')
        self.code=code;self._lib=lib;self._handle=handle;self._lock=threading.RLock();self._finalizer=weakref.finalize(self,lib.zml32_free,handle)
        self.patterns=int(lib.zml32_patterns(handle));self.syndromes=int(lib.zml32_syndromes(handle));self.logical_classes=int(lib.zml32_classes(handle));self.failure_units=int(lib.zml32_failure_units(handle));self.total_units=int(lib.zml32_total_units(handle))
        self._retained_table_bytes=int(lib.zml32_retained_table_bytes(handle));self.context_bytes=int(lib.zml32_context_bytes(handle));self.setup_heap_payload_bytes=int(lib.zml32_setup_heap_payload_bytes(handle));self._entries=1<<len(code.sx)

    @property
    def retained_table_bytes(self):return self._retained_table_bytes

    def close(self):
        with self._lock:self._finalizer();self._handle=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def _open(self):
        if self._handle is None:raise RuntimeError('native Z ML decoder already closed')
        return self._handle

    def representative(self,syn):
        if type(syn) is not int or not 0<=syn<self._entries:raise ValueError('Z syndrome range')
        out=U64()
        with self._lock:status=self._lib.zml32_query(self._open(),syn,C.byref(out))
        if status<0:raise ValueError('native Z syndrome domain')
        return int(out.value) if status else None

    def representative_batch(self,syndromes):
        """Strict uint64 vector -> (uint64 representatives, bool validity)."""
        if not isinstance(syndromes,np.ndarray) or syndromes.dtype!=np.dtype('uint64') or syndromes.ndim!=1 or syndromes.size>MAX_BATCH:
            raise ValueError('uint64 syndrome vector within query budget required')
        src=np.ascontiguousarray(syndromes);out=np.empty(src.shape,np.uint64);valid=np.empty(src.shape,np.uint8)
        with self._lock:status=self._lib.zml32_query_many(self._open(),src.ctypes.data_as(UP),out.ctypes.data_as(UP),valid.ctypes.data_as(C.POINTER(C.c_ubyte)),src.size)
        if status<0:raise ValueError('native Z syndrome batch range')
        return out,valid.astype(bool)

    def table_masks(self):
        """Explicit independent verification copy using Python uint64 sentinel.

        This allocates an expanded table only when requested. It is not part
        of retained native table memory or the normal decoding interface.
        """
        out=np.empty(self._entries,np.uint64)
        with self._lock:status=self._lib.zml32_copy_table(self._open(),out.ctypes.data_as(UP),out.size)
        if status:raise RuntimeError('native Z table copy failed')
        return out
