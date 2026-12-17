"""Experimental exact int64 structured 1-D convolution on CPU.

Optional NumPy dependency; not a trained model or general CNN backend.
"""
def sparse_conv1d(signal,kernel):
    """Linear full convolution, int64 output, explicit overflow bound.

    Dense 1-D int64 arrays, <=1M combined output entries, <=256 nonzero
    kernel taps. No silent overflow or approximation. NumPy optional.
    """
    import numpy as np
    if type(signal) is not np.ndarray or type(kernel) is not np.ndarray or signal.ndim!=1 or kernel.ndim!=1 or signal.dtype!=np.int64 or kernel.dtype!=np.int64:
        raise TypeError('require one-dimensional numpy int64 arrays')
    n,m=signal.size,kernel.size
    if not n or not m or n+m-1>1000000:raise ValueError('convolution size budget')
    taps=np.flatnonzero(kernel)
    if len(taps)>256:raise ValueError('sparse tap budget')
    bound=max(abs(int(signal.min())),abs(int(signal.max())))*sum(abs(int(kernel[i])) for i in taps)
    if bound>2**63-1:raise ValueError('convolution int64 overflow bound')
    out=np.zeros(n+m-1,dtype=np.int64)
    for i in taps:
        out[i:i+n]+=signal*kernel[i]
    return out
