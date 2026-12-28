"""Owned immutable numeric CSR chains with optional ABI-10 native plans."""
from array import array
import ctypes as C
from itertools import islice
from threading import RLock
from weakref import finalize
from .bounds import budget, MAX_ENTRIES
from .csr import CSRMatrixI64, CSR_INDEX_BYTES, csr_bytes
from .native import NativeOutputLimit, NativeInputLimit


class CSRChainPlanI64:
    """Snapshot fixed matrix coefficients and patterns; execute changed vectors.

    Use a context manager or close explicitly. Creation charges original CSR
    payload bytes, execution charges vector bytes and widest-vector output
    bytes. Retained payload excludes object/allocator overhead and scratch.
    Caller must not modify the source arrays during creation or the input
    vector during execution. After creation, the original matrices are no
    longer needed. No automatic arbitrary-precision fallback.
    """
    def __init__(self, engine, matrices, *, max_multiplications=1_000_000, projected=False, buffers=False):
        if type(projected) is not bool or type(buffers) is not bool:
            raise TypeError('projected and buffers must be bool')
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
        self._bounded_batch=getattr(lib,'gtc_csr_chain_execute_batch_bounded',None)
        if self._bounded_batch is not None:
            self._bounded_batch.argtypes=[C.c_void_p,pi,size,size,C.c_uint64,pi,size,C.c_int,size,size]
            self._bounded_batch.restype=C.c_int
        self._legacy_batch=(projected_execute if projected else getattr(lib,'gtc_csr_chain_plan_execute_batch',None))
        if self._legacy_batch is not None:
            self._legacy_batch.argtypes=[C.c_void_p,pi,size,size,C.c_uint64,pi,size]
            self._legacy_batch.restype=C.c_int
        dims, rr, cc, vv, counts = [], [], [], [], []
        direct_bytes=0
        for x in mats:
            if buffers:
                if type(x) is not tuple or len(x)!=4:
                    raise ValueError('typed descriptor must be (shape, offsets, columns, values)')
                shape,rb,cb,vb=x
                if type(shape) is not tuple or len(shape)!=2:
                    raise ValueError('invalid typed CSR shape')
                m,n=shape
                r=self._typed_view(rb,4,('i','I'));c=self._typed_view(cb,4,('i','I'));v=self._typed_view(vb,8,('q','l'))
                nnz=len(c)
                if (not all(type(d) is int and 1<=d<=MAX_ENTRIES for d in (m,n))
                        or len(r)!=m+1 or len(v)!=nnz or nnz>MAX_ENTRIES or (dims and dims[-1]!=m)):
                    raise ValueError('invalid or incompatible typed CSR chain dimensions')
                direct_bytes+=r.nbytes+c.nbytes+v.nbytes
                # Reject before copying a read-only buffer or admitting a
                # larger cumulative snapshot. The C plan repeats all checks.
                if direct_bytes>engine._max_input_bytes:
                    raise NativeInputLimit('native chain input byte budget exceeded')
                rr.append(self._typed_ptr(r,u32));cc.append(self._typed_ptr(c,u32));vv.append(self._typed_ptr(v,i64));counts.append(nnz)
            else:
                if type(x) is not CSRMatrixI64 or len(x.shape) != 2:
                    raise ValueError('CSRMatrixI64 operands required')
                m,n=x.shape
                if (not all(type(d) is int and 1 <= d <= MAX_ENTRIES for d in (m,n))
                        or len(x._rows) != m+1 or len(x._cols) != x.nnz or x.nnz > MAX_ENTRIES
                        or (dims and dims[-1] != m)):
                    raise ValueError('invalid or incompatible CSR chain dimensions')
                rr.append(self._ptr(x._rows,u32,'I'));cc.append(self._ptr(x._cols,u32,'I'))
                vv.append(self._ptr(x._values,i64,'q'));counts.append(x.nnz)
            if not dims:dims.append(m)
            dims.append(n)
        total = sum(counts)
        if total > work:
            raise ValueError('chain exceeds work budget')
        length = len(mats)
        handle, payload = C.c_void_p(), size()
        self._engine, self._execute, self._lock = engine, execute, RLock()
        self._dims, self._work = tuple(dims), total
        try:
            create_call=engine._legacy_scalar_call if buffers else engine._call
            create_call(create, length, (size*len(dims))(*dims), (pu*length)(*rr),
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

    @staticmethod
    def _typed_view(buffer,size,formats):
        v=memoryview(buffer)
        if v.ndim!=1 or not v.c_contiguous or v.itemsize!=size or v.format.lstrip('@=') not in formats:
            raise ValueError('native contiguous typed CSR buffers required')
        return v

    @staticmethod
    def _typed_ptr(view,ctype):
        n=view.nbytes//C.sizeof(ctype)
        if not n:return None
        ty=ctype*n;raw=view.cast('B')
        return ty.from_buffer_copy(raw) if raw.readonly else ty.from_buffer(raw)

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

    def _batch_limits(self, length, vector_count, work):
        if not self._finalizer.alive:
            raise ValueError('CSR chain plan is closed')
        if type(vector_count) is not int or not 1 <= vector_count <= 128:
            raise ValueError('batch must contain 1..128 vectors')
        if length!=len(self._input_coordinates)*vector_count:
            raise ValueError('incorrectly sized batch')
        work=budget(work)
        if self._work*vector_count>work:
            raise ValueError('batch exceeds work budget')
        if 8*length>self._engine._max_input_bytes:
            raise NativeInputLimit('native chain batch input byte budget exceeded')
        if 8*(len(self._output_coordinates) if self._projected else max(self._dims))*vector_count>self._engine._max_output_bytes:
            raise NativeOutputLimit('native chain batch output byte budget exceeded')
        return work,len(self._output_coordinates)*vector_count

    def _call_batch(self, v, count, length, work, o, olen):
        if self._bounded_batch is not None:
            self._engine._check(self._bounded_batch(self._handle,v,count,length,work,o,olen,
                int(self._projected),self._engine._max_input_bytes,self._engine._max_output_bytes))
            return
        if self._legacy_batch is None:
            raise NotImplementedError('native library lacks the optional CSR chain batch extension')
        lib=self._engine._lib
        previous=lib.gtc_exchange_output_limit(self._engine._max_output_bytes)
        if not previous:
            raise RuntimeError('native output budget configuration failed')
        try:
            self._engine._call(self._legacy_batch,self._handle,v,count,length,work,o,olen)
        finally:
            lib.gtc_exchange_output_limit(previous)

    def execute_batch(self, vectors, vector_count, *, max_multiplications=1_000_000):
        """Apply a chain to 1..128 dense vectors in row-major block order.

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
            if (type(vectors) is not array or vectors.typecode != 'q' or vectors.itemsize != 8):
                raise ValueError("batch must be a correctly sized array('q')")
            work,olen=self._batch_limits(len(vectors),vector_count,max_multiplications)
            output=array('q',[0])*olen
            self._call_batch(self._ptr(vectors,C.c_int64,'q'),vector_count,len(vectors),work,
                             self._ptr(output,C.c_int64,'q'),olen)
            return output

    @staticmethod
    def _i64_view(buffer, writable=False):
        v=memoryview(buffer)
        if not v.c_contiguous or v.itemsize!=8 or v.format.lstrip('@=') not in ('q','l'):
            raise ValueError('contiguous native signed-int64 buffer required')
        if writable and v.readonly:
            raise ValueError('buffer must be writable')
        return v

    @staticmethod
    def _i64_view_ptr(view):
        n=view.nbytes//8
        if not n:return None
        ty=C.c_int64*n
        # Writable contiguous inputs borrow storage; read-only inputs are
        # copied, with the same checked bounds and no writable alias.
        raw=view.cast('B')
        return ty.from_buffer_copy(raw) if raw.readonly else ty.from_buffer(raw)

    def bind_batch_buffers(self, vectors, vector_count, out, *, max_multiplications=1_000_000):
        """Bind fixed writable input/output buffers for repeated checked calls.

        Return a callable. Change the input contents between calls without
        reallocating or changing shape, type or overlap. Each call rechecks
        native arithmetic, work and byte limits and returns the *same* output
        object (not an immutable snapshot). The output is not published on
        rejection. Bound callables retain their plan and exported buffers;
        close the plan to invalidate them. No concurrent mutation or resize.
        Both buffers must be writable and disjoint.
        """
        with self._lock:
            v=self._i64_view(vectors,writable=True);o=self._i64_view(out,writable=True)
            length=v.nbytes//8;work,olen=self._batch_limits(length,vector_count,max_multiplications)
            if o.nbytes!=olen*8:
                raise ValueError('incorrectly sized output buffer')
            vp=self._i64_view_ptr(v);op=self._i64_view_ptr(o)
            if vp is not None and op is not None:
                va,oa=C.addressof(vp),C.addressof(op)
                if va<oa+o.nbytes and oa<va+v.nbytes:
                    raise ValueError('input and output buffers overlap')
        # A closure keeps raw pointers and admitted extents private, so callers
        # cannot accidentally modify a public pointer/count field. ctypes
        # exporters keep the actual underlying buffers alive.
        def run():
            with self._lock:
                if not self._finalizer.alive:
                    raise ValueError('CSR chain plan is closed')
                self._call_batch(vp,vector_count,length,work,op,olen)
                return out
        return run

    def execute_batch_buffer(self, vectors, vector_count, *, max_multiplications=1_000_000, out=None):
        """Checked batch over native contiguous signed-int64 PEP 3118 buffers.

        Input uses row-major flattened layout; writable input is borrowed,
        read-only input copied. Optional writable output is published only on
        success and is returned unchanged as an object; otherwise return a
        fresh array('q'). Buffers must not be mutated concurrently. Borrowed input/output overlap is
        rejected even if a particular chain could happen to tolerate it.
        No dtype coercion or unvalidated external-pointer path is provided.
        """
        with self._lock:
            v=self._i64_view(vectors);length=v.nbytes//8
            work,olen=self._batch_limits(length,vector_count,max_multiplications)
            output=array('q',[0])*olen if out is None else out
            o=self._i64_view(output,writable=True)
            if o.nbytes!=olen*8:
                raise ValueError('incorrectly sized output buffer')
            vp=self._i64_view_ptr(v);op=self._i64_view_ptr(o)
            if vp is not None and op is not None:
                va,oa=C.addressof(vp),C.addressof(op)
                if va<oa+o.nbytes and oa<va+v.nbytes:
                    raise ValueError('input and output buffers overlap')
            self._call_batch(vp,vector_count,length,work,op,olen)
            return output
