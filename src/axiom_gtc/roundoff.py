"""Rational IEEE binary32 error envelope for a specified dot-product algorithm.

Assumptions: round-to-nearest ties-to-even, gradual underflow, finite inputs,
no overflow, sequential rounded multiplication and addition (or tighter FMA).
No claims about arbitrary BLAS/fast-math, transcendental functions or a
complete model. Bounds include absolute underflow terms.
"""
from fractions import Fraction as F
from dataclasses import dataclass
U=F(1,2**24)
ETA=F(1,2**150)
MAX=F((2**24-1)*2**104)
@dataclass(frozen=True)
class DotEnvelope:
    magnitude:F
    rounding_error:F
    operations:int
def dot_envelope(x_abs,w_abs,*,fma=False):
    if type(x_abs) is not tuple or type(w_abs) is not tuple or len(x_abs)!=len(w_abs) or not 1<=len(x_abs)<=65536 or type(fma) is not bool:raise ValueError('dot domain')
    if any(type(x) not in (int,F) or x<0 or x>MAX for x in x_abs+w_abs):raise ValueError('exact nonnegative operand bound')
    mag=F(0);err=F(0)
    for x,w in zip(x_abs,w_abs):
        p=F(x)*F(w)
        if p>MAX:raise OverflowError('product envelope exceeds finite range')
        pe=0 if fma else U*p+ETA
        if p+pe>MAX:raise OverflowError('product rounding envelope')
        mag+=p
        if mag+err+pe>MAX:raise OverflowError('accumulator envelope exceeds finite range')
        err+=pe+U*(mag+err+pe)+ETA
        if mag+err>MAX:raise OverflowError('rounded accumulator envelope')
        if max(err.numerator.bit_length(),err.denominator.bit_length())>100000:raise ValueError('rational work budget')
    return DotEnvelope(mag,err,len(x_abs)*(1 if fma else 2))

def reduction_envelope(x_abs,w_abs,*,layout='scalar'):
    """Bound dot error for a specified native reduction layout.

    Each term traverses at most depth rounded operations. The product
    of (1+U) factors is bounded by 1/(1-depth*U). At most 2*n+32
    rounding events inject absolute error ETA; all intermediates are
    conservatively guarded against finite-range overflow. Assumes RNE
    and gradual underflow, no reassociation beyond the stated layout.
    """
    if type(x_abs) is not tuple or type(w_abs) is not tuple or len(x_abs)!=len(w_abs) or not 1<=len(x_abs)<=16384 or layout not in ('scalar','avx2_fma'):raise ValueError('reduction domain')
    if any(type(v) not in (int,F) or not 0<=v<=MAX for v in x_abs+w_abs):raise ValueError('operand bounds')
    n=len(x_abs);mag=sum((F(x)*F(w) for x,w in zip(x_abs,w_abs)),F(0))
    depth=2*n+2 if layout=='scalar' else n//16+2+8+2*(n%16)
    ops=2*n+32
    if depth*U>=1:raise ValueError('roundoff depth')
    factor=1/(1-depth*U)
    if (mag+ops*ETA)*factor>MAX:raise OverflowError('reduction overflow envelope')
    return DotEnvelope(mag,(factor-1)*mag+factor*ops*ETA,ops)
