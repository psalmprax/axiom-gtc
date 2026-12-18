"""Independent integer-domain proof receipts for packed native dot products.

The proof concerns the specified integer accumulation and signed-offset
identity, not the compiled machine instructions or nonlinear transformer.
"""
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class DotProof:
    bits:int
    features:int
    prefix:int
    shift_sum:int
    unsigned_bound:int
    signed_bound:int
    intermediate_bound:int
def prove_dot(w,bits):
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=1 or not 1<=len(w)<=16384 or type(bits) is not int or bits not in (4,8):raise ValueError('dot domain')
    if np.any(w<-(2**(bits-1))) or np.any(w>2**(bits-1)-1):raise ValueError('weight domain')
    n=len(w);prefix=n//32*32
    z=[int(v) for v in w];a=sum(abs(v) for v in z[:prefix]);b=sum(abs(v) for v in z[prefix:])
    shift=128*sum(z[:prefix])
    # Any signed int8 x maps exactly to unsigned x+128. Every vector
    # lane and prefix reduction is bounded by the sum of absolute products.
    unsigned=255*a
    signed=128*(a+b)
    # Native scalar reduction starts at -shift and adds lane partials;
    # all prefixes are bounded by absolute correction plus absolute products.
    intermediate=abs(shift)+unsigned+128*b
    if max(abs(shift),unsigned,signed,intermediate)>=2**31:raise OverflowError('int32 proof')
    return DotProof(bits,n,prefix,shift,unsigned,signed,intermediate)
def verify_dot(receipt,w):
    if type(receipt) is not DotProof:return False
    try:return receipt==prove_dot(w,receipt.bits)
    except (ValueError,TypeError,OverflowError):return False
def verify_observed(receipt,w,x,result):
    if not verify_dot(receipt,w) or type(x) is not np.ndarray or x.dtype!=np.int8 or x.shape!=w.shape or type(result) is not int:return False
    p=receipt.prefix
    q=sum((int(a)+128)*int(b) for a,b in zip(x[:p],w[:p]))-receipt.shift_sum+sum(int(a)*int(b) for a,b in zip(x[p:],w[p:]))
    return q==result and abs(q)<=receipt.signed_bound
