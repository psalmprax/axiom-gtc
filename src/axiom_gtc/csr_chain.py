"""Bounded native CSR matrix-chain action on a dense int64 vector."""
from array import array
import ctypes as C
from itertools import islice
from .bounds import budget, MAX_ENTRIES
from .csr import CSRMatrixI64


def chain_apply(engine, matrices, vector, *, max_multiplications=1_000_000):
    """Compute A0 @ (A1 @ (... @ vector)) exactly or reject.

    Aggregate work counts all stored matrix coefficients. Input bytes count
    all CSR arrays and the dense vector; output bytes bound one dense vector
    of the widest dimension. No arbitrary-precision fallback is implicit.
    Caller must not mutate backing arrays during execution.
    """
    mats = tuple(islice(iter(matrices), 129))
    if not 1 <= len(mats) <= 128:
        raise ValueError('chain must contain 1..128 matrices')
    if type(vector) is not array or vector.typecode != 'q' or vector.itemsize != 8:
        raise ValueError("dense vector must be array('q') with 64-bit items")
    work = budget(max_multiplications)
    dims = []
    def ptr(buf, ctype, code):
        if type(buf) is not array or buf.typecode != code or buf.itemsize != C.sizeof(ctype):
            raise ValueError('invalid typed CSR array')
        return (ctype*len(buf)).from_buffer(buf) if buf else None
    u32, i64, size = C.c_uint32, C.c_int64, C.c_size_t
    pu, pi = C.POINTER(u32), C.POINTER(i64)
    row_refs, col_refs, val_refs, counts = [], [], [], []
    for x in mats:
        if type(x) is not CSRMatrixI64 or len(x.shape) != 2:
            raise ValueError('CSRMatrixI64 operands required')
        m,n = x.shape
        if (not all(type(d) is int and 1<=d<=MAX_ENTRIES for d in (m,n))
                or len(x._rows)!=m+1 or len(x._cols)!=x.nnz or x.nnz>MAX_ENTRIES
                or (dims and dims[-1]!=m)):
            raise ValueError('invalid or incompatible CSR chain dimensions')
        if not dims: dims.append(m)
        dims.append(n)
        row_refs.append(ptr(x._rows,u32,'I'))
        col_refs.append(ptr(x._cols,u32,'I'))
        val_refs.append(ptr(x._values,i64,'q'))
        counts.append(x.nnz)
    if len(vector)!=dims[-1]: raise ValueError('dense vector length differs from chain')
    try:
        fn=engine._lib.gtc_csr_chain_apply_i64
    except AttributeError as exc:
        raise NotImplementedError('native library lacks the optional CSR chain extension') from exc
    fn.argtypes=[size,C.POINTER(size),C.POINTER(pu),C.POINTER(pu),C.POINTER(pi),
                 C.POINTER(size),pi,size,C.c_uint64,pi,size]
    fn.restype=C.c_int
    output=array('q',[0])*dims[0]
    length=len(mats)
    # Keep exported buffers alive across the native call.
    rows=(pu*length)(*row_refs); cols=(pu*length)(*col_refs); vals=(pi*length)(*val_refs)
    lib=engine._lib
    previous=lib.gtc_exchange_output_limit(engine._max_output_bytes)
    if not previous: raise RuntimeError('native output budget configuration failed')
    try:
        engine._call(fn,length,(size*len(dims))(*dims),rows,cols,vals,(size*length)(*counts),
                     ptr(vector,i64,'q'),len(vector),work,ptr(output,i64,'q'),len(output))
    finally:
        lib.gtc_exchange_output_limit(previous)
    return output
