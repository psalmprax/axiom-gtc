"""Bounded sparse restriction certificates and strict JSON ingress.

Independent of native execution. Coordinate data are canonical, row-major
lexicographically sorted, nonzero and duplicate-free. No dense tensor allocation.
"""
import json
from fractions import Fraction
from itertools import product
from math import gcd, prod
from .finite_certificates import _field, _q, _reduce

MAX_DIM = 10**9
MAX_STORED = 4096
MAX_WORK = 65536
MAX_JSON = 131072
MAX_DEPTH = 12


def _shape(shape):
    if type(shape) not in (tuple,list) or not 1 <= len(shape) <= 6 or any(type(d) is not int or not 1 <= d <= MAX_DIM for d in shape):
        raise ValueError('invalid sparse shape')
    return tuple(shape)


def _coeff(value, prime):
    if prime is None:
        v = _q(value)
    else:
        if type(value) is not int or not 0 <= value < prime:
            raise ValueError('noncanonical field coefficient')
        v = value
    if not v:
        raise ValueError('explicit sparse zero')
    return v


def _entries(shape, entries, prime):
    if type(entries) not in (list,tuple) or len(entries) > MAX_STORED:
        raise ValueError('sparse entry count exceeded')
    result = {}
    previous = None
    for row in entries:
        if type(row) not in (list,tuple) or len(row) != 2:
            raise ValueError('invalid sparse entry')
        ix,value = row
        if type(ix) not in (list,tuple) or len(ix) != len(shape) or any(type(i) is not int or not 0 <= i < d for i,d in zip(ix,shape)):
            raise ValueError('invalid coordinate')
        ix = tuple(ix)
        if previous is not None and ix <= previous:
            raise ValueError('unsorted or duplicate coordinates')
        previous = ix
        result[ix] = _coeff(value,prime)
    return result


def verify_sparse_restriction(source_shape, source, target_shape, target, maps, *, prime=None):
    """Check all output coefficients, including implicit zero coordinates.

    Maps have shape (target dimension, source dimension); entries are
    ((out,in), nonzero coefficient). Work preflight counts expanded paths.
    Exceeding any budget raises, never returns mathematical false.
    """
    s,t = _shape(source_shape),_shape(target_shape)
    _field(prime)
    if len(s) != len(t) or type(maps) not in (tuple,list) or len(maps) != len(s):
        raise ValueError('one sparse map per leg required')
    blocks = (source,target,*maps)
    if any(type(x) not in (tuple,list) for x in blocks) or sum(map(len,blocks)) > MAX_STORED:
        raise ValueError('aggregate input entry budget exceeded')
    a = _entries(s,source,prime)
    b = _entries(t,target,prime)
    indexed = []
    for n,m,block in zip(s,t,maps):
        by_input = {}
        for (out,inp),v in _entries((m,n),block,prime).items():
            by_input.setdefault(inp,[]).append((out,v))
        indexed.append(by_input)
    work = len(a)*len(s)
    for ix in a:
        work += prod(len(index.get(i,())) for index,i in zip(indexed,ix))*(len(s)+1)
        if work > MAX_WORK:
            raise ValueError('sparse expansion work exceeded')
    acc = {}
    for ix,value in a.items():
        choices = [index.get(i,()) for index,i in zip(indexed,ix)]
        for path in product(*choices):
            out = tuple(j for j,_ in path)
            v = value
            for _,factor in path:
                v = _reduce(v*factor,prime)
            v = _reduce(acc.get(out,0)+v,prime)
            if v:
                if out not in acc and len(acc) >= MAX_STORED:
                    raise ValueError('sparse accumulator entry budget exceeded')
                acc[out] = v
            else:
                acc.pop(out,None)
    return acc == b


def _json_int(s):
    if len(s.lstrip('-')) > 78 or s == '-0':
        raise ValueError('noncanonical or oversized integer')
    value = int(s)
    if value.bit_length() > 256:
        raise ValueError('integer bit cap exceeded')
    return value


def _reject(_):
    raise ValueError('floating point and nonfinite JSON values forbidden')


def _object(pairs):
    out = {}
    for k,v in pairs:
        if k in out:
            raise ValueError('duplicate JSON key')
        out[k] = v
    return out


def _depth(text):
    depth = 0
    quoted = escaped = False
    for ch in text:
        if quoted:
            if escaped:
                escaped = False
            elif ch == chr(92):
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in '[{':
            depth += 1
            if depth > MAX_DEPTH:
                raise ValueError('JSON nesting budget exceeded')
        elif ch in ']}':
            depth -= 1
            if depth < 0:
                raise ValueError('invalid JSON nesting')


def _wire_entries(entries, prime):
    if type(entries) is not list or len(entries) > MAX_STORED:
        raise ValueError('invalid wire entries')
    out = []
    for row in entries:
        if type(row) is not list or len(row) != 2:
            raise ValueError('invalid wire entry')
        ix,v = row
        if prime is None and type(v) is list:
            if len(v) != 2 or any(type(x) is not int for x in v):
                raise ValueError('invalid rational pair')
            n,d = v
            if d <= 1 or gcd(n,d) != 1:
                raise ValueError('noncanonical rational pair')
            v = Fraction(n,d)
        if type(v) not in (int,Fraction):
            raise ValueError('invalid wire coefficient')
        out.append((ix,v))
    return out


def verify_sparse_json(payload):
    """Version 1 sparse restriction only; ASCII bytes, exact JSON numbers.

    Prime null denotes Q. Rational nonintegers use reduced [numerator,
    denominator] pairs with positive denominator > 1. No unknown fields,
    duplicate keys, implicit coercions, floating point or executable input.
    """
    if type(payload) is not bytes or len(payload) > MAX_JSON:
        raise ValueError('JSON byte budget or type exceeded')
    text = payload.decode('ascii')
    _depth(text)
    obj = json.loads(text,parse_int=_json_int,parse_float=_reject,
                     parse_constant=_reject,object_pairs_hook=_object)
    keys = {'version','kind','prime','source_shape','source','target_shape','target','maps'}
    if type(obj) is not dict or set(obj) != keys or type(obj['version']) is not int or obj['version'] != 1 or obj['kind'] != 'sparse_restriction':
        raise ValueError('unsupported certificate schema')
    p = obj['prime']
    _field(p)
    s,t = _shape(obj['source_shape']),_shape(obj['target_shape'])
    maps = obj['maps']
    if type(maps) is not list or len(maps) != len(s) or len(s) != len(t):
        raise ValueError('invalid wire map count')
    blocks = (obj['source'],obj['target'],*maps)
    if any(type(x) is not list for x in blocks) or sum(map(len,blocks)) > MAX_STORED:
        raise ValueError('aggregate wire entry budget exceeded')
    return verify_sparse_restriction(s,_wire_entries(obj['source'],p),
                                     t,_wire_entries(obj['target'],p),
                                     [_wire_entries(m,p) for m in maps],prime=p)
