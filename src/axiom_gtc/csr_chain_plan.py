"""Owned immutable numeric CSR chains with optional ABI-10 native plans."""
from array import array
import ctypes as C
from itertools import islice
from threading import RLock
from weakref import finalize
from .bounds import budget, MAX_ENTRIES
from .csr import CSRMatrixI64, CSR_INDEX_BYTES, csr_bytes
from .native import NativeOutputLimit


class CSRChainPlanI64:
    """Snapshot fixed matrix coefficients and patterns; execute changed vectors.

    Use a context manager or close explicitly. Creation charges original CSR
    payload bytes, execution charges vector bytes and widest-vector output
    bytes. Retained payload excludes object/allocator overhead and scratch.
    Caller must not modify the source arrays during creation or the input
    vector during execution. After creation, the original matrices are no
    longer needed. No automatic arbitrary-precision fallback.
    """
    def __init__(self, engine, matrices, *, max_multiplications=1_000_000, projected=False):
        if type(projected) is not bool:
            raise TypeError('projected must be bool')
        self._projected = projected
        mats = tuple(islice(iter(matrices), 129))
        if not 1 <= len(mats) <= 128:
            raise ValueError('chain must contain 1..128 matrices')
        work = budget(max_multiplications)
        size, u32, i64 = C.c_size_t, C.c_uint32, C.c_int64
        pu, pi = C.POINTER(u32), C.POINTER(i64)
        lib = engine._lib
        try:
            create = lib.gtc_csr_chain_projected_create if projected else lib.gtc_csr_chain_plan_create
            if projected:
                coordinates = lib.gtc_csr_chain_projected_coordinates
                projected_execute = lib.gtc_csr_chain_projected_execute
            execute = lib.gtc_csr_chain_plan_execute
            free = lib.gtc_csr_chain_plan_free
        except AttributeError as exc:
            raise NotImplementedError('native library lacks the optional CSR chain plan extension') from exc
        create.argtypes = [size, C.POINTER(size), C.POINTER(pu), C.POINTER(pu),
                           C.POINTER(pi), C.POINTER(size), C.c_uint64,
                           C.POINTER(C.c_void_p), C.POINTER(size)]
        create.restype = C.c_int
        execute.argtypes = [C.c_void_p, pi, size, C.c_uint64, pi, size]
        execute.restype = C.c_int
        free.argtypes = [C.c_void_p]
        free.restype = None
        dims, rr, cc, vv, counts = [], [], [], [], []
        for x in mats:
            if type(x) is not CSRMatrixI64 or len(x.shape) != 2:
                raise ValueError('CSRMatrixI64 operands required')
            m, n = x.shape
            if (not all(type(d) is int and 1 <= d <= MAX_ENTRIES for d in (m,n))
                    or len(x._rows) != m+1 or len(x._cols) != x.nnz or x.nnz > MAX_ENTRIES
                    or (dims and dims[-1] != m)):
                raise ValueError('invalid or incompatible CSR chain dimensions')
            if not dims:
                dims.append(m)
            dims.append(n)
            rr.append(self._ptr(x._rows, u32, 'I'))
            cc.append(self._ptr(x._cols, u32, 'I'))
            vv.append(self._ptr(x._values, i64, 'q'))
            counts.append(x.nnz)
        total = sum(counts)
        if total > work:
            raise ValueError('chain exceeds work budget')
        length = len(mats)
        handle, payload = C.c_void_p(), size()
        self._engine, self._execute, self._lock = engine, execute, RLock()
        self._dims, self._work = tuple(dims), total
        try:
            engine._call(create, length, (size*len(dims))(*dims), (pu*length)(*rr),
                         (pu*length)(*cc), (pi*length)(*vv), (size*length)(*counts),
                         work, C.byref(handle), C.byref(payload))
            original_bytes = sum(csr_bytes(m,nnz) for m,nnz in zip(dims,counts))
            if not handle.value or payload.value > original_bytes+(CSR_INDEX_BYTES*dims[-1] if projected else 0):
                raise RuntimeError('invalid native CSR chain plan')
            self._input_coordinates, self._output_coordinates = range(dims[-1]), range(dims[0])
            if projected:
                coordinates.argtypes = [C.c_void_p,pu,size,pu,size,C.POINTER(size),C.POINTER(size)]
                coordinates.restype = C.c_int
                ni,no = size(),size()
                engine._call(coordinates,handle,None,0,None,0,C.byref(ni),C.byref(no))
                if ni.value>dims[-1] or no.value>dims[0]:
                    raise RuntimeError('invalid native projected coordinate counts')
                if 4*(ni.value+no.value)>engine._max_output_bytes:
                    raise NativeOutputLimit('projected coordinate byte budget exceeded')
                ins,outs = (u32*ni.value)(),(u32*no.value)()
                previous=lib.gtc_exchange_output_limit(engine._max_output_bytes)
                if not previous:
                    raise RuntimeError('native output budget configuration failed')
                try:
                    engine._call(coordinates,handle,ins,len(ins),outs,len(outs),C.byref(ni),C.byref(no))
                finally:
                    lib.gtc_exchange_output_limit(previous)
                if ni.value!=len(ins) or no.value!=len(outs):
                    raise RuntimeError('native projected coordinate counts changed')
                self._input_coordinates,self._output_coordinates=tuple(ins),tuple(outs)
                for coords,dim in ((self._input_coordinates,dims[-1]),(self._output_coordinates,dims[0])):
                    if any(c>=dim for c in coords) or any(a>=b for a,b in zip(coords,coords[1:])):
                        raise RuntimeError('invalid native projected coordinates')
                self._projected_execute=projected_execute
            self._handle, self._payload = handle, payload.value
            self._finalizer = finalize(self, free, handle)
        except BaseException:
            if handle.value:
                free(handle)
            raise

    @staticmethod
    def _ptr(buf, ctype, code):
        if type(buf) is not array or buf.typecode != code or buf.itemsize != C.sizeof(ctype):
            raise ValueError('invalid typed CSR array or dense vector')
        return (ctype*len(buf)).from_buffer(buf) if buf else None

    @property
    def shape(self):
        return self._dims[0], self._dims[-1]

    @property
    def input_coordinates(self):
        """Original coordinates represented by the packed input rows."""
        return self._input_coordinates

    @property
    def output_coordinates(self):
        """Original coordinates represented by the packed result rows."""
        return self._output_coordinates

    @property
    def stored_coefficients(self):
        return self._work

    @property
    def retained_payload_bytes(self):
        return self._payload

    def close(self):
        with self._lock:
            self._finalizer()

    def __enter__(self):
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('CSR chain plan is closed')
        return self

    def __exit__(self, *exc):
        self.close()

    def execute(self, vector, *, max_multiplications=1_000_000):
        if self._projected:
            return self.execute_batch(vector,1,max_multiplications=max_multiplications)
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('CSR chain plan is closed')
            v = self._ptr(vector, C.c_int64, 'q')
            if len(vector) != self._dims[-1]:
                raise ValueError('dense vector length differs from chain')
            work = budget(max_multiplications)
            if self._work > work:
                raise ValueError('chain exceeds work budget')
            if 8*max(self._dims) > self._engine._max_output_bytes:
                raise NativeOutputLimit('native chain output byte budget exceeded')
            output = array('q', [0])*self._dims[0]
            lib = self._engine._lib
            previous = lib.gtc_exchange_output_limit(self._engine._max_output_bytes)
            if not previous:
                raise RuntimeError('native output budget configuration failed')
            try:
                self._engine._call(self._execute, self._handle, v, len(vector), work,
                                   self._ptr(output,C.c_int64,'q'), len(output))
            finally:
                lib.gtc_exchange_output_limit(previous)
            return output

    def execute_batch(self, vectors, vector_count, *, max_multiplications=1_000_000):
        """Apply the chain to 1..128 dense vectors in row-major block order.

        Input element (i,j) is vectors[i*vector_count+j]. Return a flat
        array('q') with the same layout for output coordinates. Aggregate
        work charges every stored coefficient for every vector. Output byte
        budget covers a widest-dimension block; scratch is additional.
        Projected plans use input_coordinates/output_coordinates row order;
        omitted input coordinates are zero, and structural output may contain
        numeric zeros. Output budget covers max(output rows, scratch slots).
        Any invalid lane rejects the whole batch. No implicit fallback.
        """
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('CSR chain plan is closed')
            if type(vector_count) is not int or not 1 <= vector_count <= 128:
                raise ValueError('batch must contain 1..128 vectors')
            if (type(vectors) is not array or vectors.typecode != 'q'
                    or vectors.itemsize != 8 or len(vectors) != len(self._input_coordinates)*vector_count):
                raise ValueError("batch must be a correctly sized array('q')")
            work = budget(max_multiplications)
            if self._work*vector_count > work:
                raise ValueError('batch exceeds work budget')
            from .native import NativeInputLimit
            if 8*len(vectors) > self._engine._max_input_bytes:
                raise NativeInputLimit('native chain batch input byte budget exceeded')
            if 8*(len(self._output_coordinates) if self._projected else max(self._dims))*vector_count > self._engine._max_output_bytes:
                raise NativeOutputLimit('native chain batch output byte budget exceeded')
            lib = self._engine._lib
            try:
                fn = self._projected_execute if self._projected else lib.gtc_csr_chain_plan_execute_batch
            except AttributeError as exc:
                raise NotImplementedError('native library lacks the optional CSR chain batch extension') from exc
            size, pi = C.c_size_t, C.POINTER(C.c_int64)
            fn.argtypes = [C.c_void_p, pi, size, size, C.c_uint64, pi, size]
            fn.restype = C.c_int
            output = array('q', [0])*(len(self._output_coordinates)*vector_count)
            previous = lib.gtc_exchange_output_limit(self._engine._max_output_bytes)
            if not previous:
                raise RuntimeError('native output budget configuration failed')
            try:
                self._engine._call(fn, self._handle, self._ptr(vectors,C.c_int64,'q'),
                                   vector_count,len(vectors),work,self._ptr(output,C.c_int64,'q'),len(output))
            finally:
                lib.gtc_exchange_output_limit(previous)
            return output
