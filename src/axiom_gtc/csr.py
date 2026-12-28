"""Owned, reusable CSR buffers for certified exact signed-int64 matrices."""
import ctypes as C
from array import array
from itertools import islice, repeat
from operator import lt, le
from .bounds import MAX_DIM, MAX_ENTRIES
from .sparse import SparseTensor

I64_MAX = (1 << 63) - 1
# Binary CSR layout shared with the native ABI (gtc.cpp entry_bytes): uint32
# row offsets and column indices, int64 values. Derived from the C types the
# ABI declares rather than repeated as literals in each byte-budget check.
CSR_INDEX_BYTES = C.sizeof(C.c_uint32)
CSR_ENTRY_BYTES = C.sizeof(C.c_uint32) + C.sizeof(C.c_int64)


def csr_bytes(rows, nnz):
    """Binary size of a CSR matrix with `rows` rows and `nnz` stored entries."""
    return CSR_INDEX_BYTES*(rows + 1) + CSR_ENTRY_BYTES*nnz


class CSRMatrixI64:
    """Canonical CSR with owned native-endian buffers; no decimal encoding.

    Public views are read-only. Do not mutate backing storage through private
    attributes or memoryview.obj, especially during a native call.
    """
    __slots__ = ('_shape', '_rows', '_cols', '_values', '_max_abs')

    @classmethod
    def from_sparse(cls, tensor):
        if type(tensor) is not SparseTensor or len(tensor.shape) != 2:
            raise TypeError('rank-two SparseTensor required')
        m, n = tensor.shape
        rows = array('I', [0]) * (m + 1)
        cols, values = array('I'), array('q')
        if rows.itemsize != 4 or values.itemsize != 8:
            raise RuntimeError('unsupported CSR buffer widths')
        largest = 0
        for (i,j), v in tensor.entries:
            if type(v) is not int or not -I64_MAX <= v <= I64_MAX:
                raise ValueError('CSR requires signed int64 integers, excluding INT64_MIN')
            rows[i+1] += 1
            cols.append(j)
            values.append(v)
            magnitude = abs(v)
            if magnitude > largest:
                largest = magnitude
        for i in range(m):
            rows[i+1] += rows[i]
        return cls._from_buffers((m,n), rows, cols, values, largest)

    @classmethod
    def from_csr_buffers(cls, shape, row_offsets, columns, values):
        """Snapshot canonical native-endian typed CSR buffers without COO objects.

        Offsets/columns accept contiguous 1-D signed or unsigned 32-bit
        buffers; negative signed indices are rejected after the owned copy.
        Coefficients require contiguous 1-D signed 64-bit buffers. No float,
        byte-string reinterpretation, non-native byte order or implicit cast.
        Source buffers may be read-only but must not be modified concurrently
        with copying. Construction validates every offset, row ordering and
        coefficient; the native plan independently validates again.
        """
        if type(shape) is not tuple or len(shape)!=2 or any(type(d) is not int or not 1<=d<=MAX_DIM for d in shape):
            raise ValueError('invalid CSR shape')
        m,n=shape
        def view(x, size, formats):
            v=memoryview(x)
            if v.ndim!=1 or not v.c_contiguous or v.itemsize!=size or v.format.lstrip('@=') not in formats:
                raise ValueError('native contiguous typed CSR buffers required')
            return v
        r=view(row_offsets,4,('i','I'));c=view(columns,4,('i','I'));v=view(values,8,('q','l'))
        nnz=len(c)
        if len(r)!=m+1 or len(v)!=nnz or nnz>MAX_ENTRIES:
            raise ValueError('invalid CSR buffer lengths')
        rows,cols,data=array('I'),array('I'),array('q')
        if rows.itemsize!=4 or data.itemsize!=8:
            raise RuntimeError('unsupported CSR buffer widths')
        rows.frombytes(r.cast('B'));cols.frombytes(c.cast('B'));data.frombytes(v.cast('B'))
        if rows[0]!=0 or rows[-1]!=nnz or not all(map(le,rows,islice(rows,1,None))):
            raise ValueError('invalid CSR row offsets')
        if nnz:
            if max(cols)>=n or 0 in data or min(data)<-I64_MAX:
                raise ValueError('invalid CSR column or coefficient')
            for lo,hi in zip(rows,islice(rows,1,None)):
                if hi-lo>1:
                    row=cols[lo:hi]
                    if not all(map(lt,row,islice(row,1,None))):
                        raise ValueError('CSR row columns must be strictly increasing')
            largest=max(abs(min(data)),abs(max(data)))
        else:largest=0
        return cls._from_buffers(shape,rows,cols,data,largest)

    @classmethod
    def _from_buffers(cls, shape, rows, cols, values, largest=None):
        obj = object.__new__(cls)
        obj._shape, obj._rows, obj._cols, obj._values = shape, rows, cols, values
        # A native result already has certified values. Avoid scanning every
        # output coefficient just to cache a bound that may never be used;
        # _magnitude() computes it on first use instead.
        obj._max_abs = largest
        return obj

    def _magnitude(self):
        """Largest stored |value|; computed once on first use for native results."""
        if self._max_abs is None:
            self._max_abs = max(map(abs, self._values), default=0)
        return self._max_abs

    @property
    def shape(self): return self._shape

    @property
    def row_offsets(self): return memoryview(self._rows).toreadonly()

    @property
    def columns(self): return memoryview(self._cols).toreadonly()

    @property
    def values(self): return memoryview(self._values).toreadonly()

    @property
    def nnz(self): return len(self._values)

    @property
    def nbytes(self): return csr_bytes(len(self._rows) - 1, self.nnz)

    def to_sparse(self):
        m,n = self.shape
        rows,cols,values = self._rows,self._cols,self._values
        if len(rows)!=m+1 or rows[0]!=0 or rows[-1]!=len(cols) or len(cols)!=len(values):
            raise RuntimeError('invalid native CSR lengths')
        entries=[]
        for i in range(m):
            start,end=rows[i],rows[i+1]
            if not start<=end<=len(values): raise RuntimeError('invalid native CSR offsets')
            if start==end:
                continue
            if end-start<=8:
                previous=-1
                for j,v in zip(cols[start:end],values[start:end]):
                    if not previous<j<n or not v:
                        raise RuntimeError('invalid native CSR entry')
                    entries.append(((i,j),v))
                    previous=j
                continue
            indices=cols[start:end].tolist()
            coefficients=values[start:end].tolist()
            # C-level iteration for order checking and materialization;
            # still reject duplicates, disorder, range errors and zeros.
            if (indices[0]<0 or indices[-1]>=n or 0 in coefficients
                    or not all(map(lt,indices,islice(indices,1,None)))):
                raise RuntimeError('invalid native CSR entry')
            entries.extend(zip(zip(repeat(i),indices),coefficients))
        obj=object.__new__(SparseTensor)
        object.__setattr__(obj,'shape',self.shape)
        object.__setattr__(obj,'entries',tuple(entries))
        return obj
