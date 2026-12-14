"""Fixed absolute-precision integral p-adic arithmetic (Z/p**N Z).

A canonical residue represents an equivalence class, not an exact p-adic
number. Negative valuations and division by nonunits are deliberately rejected;
precision-changing Q_p ball arithmetic is a separate capability.
"""
from fractions import Fraction
from .bounds import exact, MAX_BITS
from .core import _prime, _integer

OPERATIONS = ('reduce','add','sub','mul','inv','div')


def _arguments(a,p,precision,operation,b):
    _integer(p);_integer(precision)
    if not 2<=p<=2**31-1 or not 1<=precision<MAX_BITS:
        raise ValueError('invalid p-adic prime or precision')
    if type(operation) is not str or operation not in OPERATIONS:
        raise ValueError('unsupported p-adic operation')
    if (b is None)!=(operation in ('reduce','inv')):
        raise ValueError('invalid p-adic operand count')
    a=exact(a)
    if b is not None: b=exact(b)
    return a,b


def padic_ring(a,p,precision,*,operation='reduce',b=None):
    """Return the canonical integer residue at precision p**precision.

    Rational inputs must be p-integral (reduced denominator coprime to p).
    Inversion/division require a unit. The modulus may use at most 4096 bits.
    """
    a,b=_arguments(a,p,precision,operation,b)
    _prime(p)
    modulus=p**precision
    if modulus.bit_length()>MAX_BITS: raise ValueError('p-adic modulus bit budget exceeded')
    def reduce(q):
        q=Fraction(q)
        return q.numerator*pow(q.denominator,-1,modulus)%modulus
    x=reduce(a)
    if operation=='reduce': return x
    if operation=='inv': return pow(x,-1,modulus)
    y=reduce(b)
    if operation=='add': return (x+y)%modulus
    if operation=='sub': return (x-y)%modulus
    if operation=='mul': return x*y%modulus
    return x*pow(y,-1,modulus)%modulus
