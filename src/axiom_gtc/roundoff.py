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

@dataclass(frozen=True)
class QuantizedDotEnvelope:
    weight_approximation:F
    activation_approximation:F
    rounding_error:F
    magnitude:F
    @property
    def total_error(self):return self.weight_approximation+self.activation_approximation+self.rounding_error

def quantized_projection_envelope(weight,q,scale,x,activation_error=F(0),*,layout='scalar',bias=F(0)):
    """Compose original-weight, activation and specified dot/scale/bias errors.

    Inputs are exact rational original weights, integer reconstructed weight
    codes, positive binary32 scale, reference activation absolute bounds and
    a uniform activation approximation bound. Native order is dot(q,x')
    followed by rounded multiplication by scale and rounded bias addition.
    Does not cover residual integer two-term order or arbitrary BLAS.
    """
    if any(type(t) is not tuple for t in (weight,q,x)) or not 1<=len(weight)==len(q)==len(x)<=16384 or any(type(v) not in (int,F) or abs(v)>MAX for v in weight) or any(type(v) is not int or not -32768<=v<=32767 for v in q):raise ValueError('projection domain')
    if type(scale) is not F or not 0<scale<=MAX or type(activation_error) not in (int,F) or activation_error<0 or type(bias) not in (int,F) or abs(bias)>MAX or any(type(v) not in (int,F) or not 0<=v<=MAX for v in x):raise ValueError('projection bound')
    werr=sum((abs(F(w)-scale*k)*a for w,k,a in zip(weight,q,x)),F(0))
    aerr=scale*sum(abs(k) for k in q)*activation_error
    env=reduction_envelope(tuple(F(a)+activation_error for a in x),tuple(abs(k) for k in q),layout=layout)
    mag=(env.magnitude+env.rounding_error)*scale
    if mag>MAX:raise OverflowError('scaled projection')
    mulerr=U*mag+ETA
    bmag=mag+mulerr+abs(bias)
    if bmag>MAX or bmag+U*bmag+ETA>MAX:raise OverflowError('projection epilogue')
    fp=scale*env.rounding_error+mulerr+U*bmag+ETA
    return QuantizedDotEnvelope(werr,aerr,fp,env.magnitude*scale+abs(bias))
