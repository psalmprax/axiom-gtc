"""Reusable exact int64 CSR multiplication schedule (optional ABI 10 extension)."""
from array import array
import ctypes as C
from threading import RLock
from weakref import finalize
from .bounds import budget, MAX_ENTRIES
from .csr import CSRMatrixI64, csr_bytes
from .native import NativeOutputLimit


class CSRPlanI64:
    """Fixed canonical sparsity patterns, independently validated numeric values.

    Use as a context manager or close explicitly. Replacement array('q')
    values must follow the original CSR entry order and remain nonzero.
    No backing buffer may be resized or mutated during a native call.
    Symbolic support, not actual surviving entries, must fit output limits.
    """
    def __init__(self, engine, a, b, *, max_multiplications=1_000_000,
                 max_output_entries=MAX_ENTRIES):
        if type(a) is not CSRMatrixI64 or type(b) is not CSRMatrixI64 or a.shape[1]!=b.shape[0]:
            raise ValueError('compatible CSRMatrixI64 operands required')
        work=budget(max_multiplications)
        cap=budget(max_output_entries,MAX_ENTRIES)
        lib=engine._lib
        try:
            create=lib.gtc_csr_plan_create
            execute=lib.gtc_csr_plan_execute
            free=lib.gtc_csr_plan_free
        except AttributeError as exc:
            raise NotImplementedError('native library lacks the optional CSR plan extension') from exc
        size=C.c_size_t; u32=C.POINTER(C.c_uint32); i64=C.POINTER(C.c_int64)
        create.argtypes=[size,size,size,u32,u32,size,u32,u32,size,C.c_uint64,size,
                         C.POINTER(C.c_void_p),C.POINTER(size),C.POINTER(size)]
        create.restype=C.c_int
        execute.argtypes=[C.c_void_p,i64,size,i64,size,C.c_uint64,size,u32,u32,i64,size,C.POINTER(size)]
        execute.restype=C.c_int
        free.argtypes=[C.c_void_p];free.restype=None
        for x in (a,b):
            if (not all(type(d) is int and 1<=d<=MAX_ENTRIES for d in x.shape)
                    or len(x._rows)!=x.shape[0]+1 or len(x._cols)!=x.nnz or x.nnz>MAX_ENTRIES):
                raise ValueError('invalid CSR buffer lengths')
            self._ptr(x._values,C.c_int64,'q')
        self._engine=engine;self._execute=execute;self._lock=RLock()
        self._shape=(a.shape[0],b.shape[1]);self._counts=(a.nnz,b.nnz)
        self._defaults=(a._values,b._values)
        handle=C.c_void_p();nnz=size();products=size()
        def pattern(x):
            return (self._ptr(x._rows,C.c_uint32,'I'),self._ptr(x._cols,C.c_uint32,'I'),x.nnz)
        try:
            engine._call(create,a.shape[0],a.shape[1],b.shape[1],*pattern(a),*pattern(b),
                         work,cap,C.byref(handle),C.byref(nnz),C.byref(products))
            if not handle.value or nnz.value>cap or products.value>min(work,1_000_000):
                raise RuntimeError('invalid native CSR plan')
            self._handle=handle;self._nnz=nnz.value;self._products=products.value
            self._finalizer=finalize(self,free,handle)
        except BaseException:
            if handle.value:free(handle)
            raise

    @staticmethod
    def _ptr(buf,ctype,code):
        if type(buf) is not array or buf.typecode!=code or buf.itemsize!=C.sizeof(ctype):
            raise ValueError('invalid typed CSR array')
        return (ctype*len(buf)).from_buffer(buf) if buf else None

    @property
    def shape(self): return self._shape

    @property
    def symbolic_nnz(self): return self._nnz

    @property
    def matching_products(self): return self._products

    def close(self):
        with self._lock:self._finalizer()

    def __enter__(self):
        with self._lock:
            if not self._finalizer.alive:raise ValueError('CSR plan is closed')
        return self

    def __exit__(self,*exc): self.close()

    def execute(self,a_values=None,b_values=None,*,max_multiplications=1_000_000,
                max_output_entries=MAX_ENTRIES):
        with self._lock:
            if not self._finalizer.alive:raise ValueError('CSR plan is closed')
            a=self._defaults[0] if a_values is None else a_values
            b=self._defaults[1] if b_values is None else b_values
            av=self._ptr(a,C.c_int64,'q');bv=self._ptr(b,C.c_int64,'q')
            if (len(a),len(b))!=self._counts:raise ValueError('CSR value lengths differ from plan')
            work=budget(max_multiplications);cap=budget(max_output_entries,MAX_ENTRIES)
            if self._products>work or self._nnz>cap:raise ValueError('symbolic plan exceeds resource budget')
            m,_=self._shape
            if csr_bytes(m,self._nnz)>self._engine._max_output_bytes:
                raise NativeOutputLimit('symbolic CSR output byte budget exceeded')
            rows=array('I',[0])*(m+1);cols=array('I',[0])*self._nnz;values=array('q',[0])*self._nnz
            count=C.c_size_t();lib=self._engine._lib
            previous=lib.gtc_exchange_output_limit(self._engine._max_output_bytes)
            if not previous:raise RuntimeError('native output budget configuration failed')
            # Hold the output views by name and release them before resizing
            # the arrays below (resizing fails while a buffer export is alive).
            outputs=(self._ptr(rows,C.c_uint32,'I'),self._ptr(cols,C.c_uint32,'I'),self._ptr(values,C.c_int64,'q'))
            try:
                self._engine._call(self._execute,self._handle,av,len(a),bv,len(b),work,cap,
                    *outputs,self._nnz,C.byref(count))
            finally:
                lib.gtc_exchange_output_limit(previous)
                del outputs
            if count.value>self._nnz or rows[-1]!=count.value:raise RuntimeError('invalid native CSR result')
            del cols[count.value:];del values[count.value:]
            return CSRMatrixI64._from_buffers(self._shape,rows,cols,values)
