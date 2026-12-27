"""AXIOM-IR R1: typed, source-bound GF(2^d) multiplication interfaces.

This is a proposal adapter, not an admission authority. Existing GTC tower
arithmetic supplies exact terms. All wires in the three-bank multiply oracle
are arbitrary inputs; no zero-target or hidden clean ancilla assumption.
"""
from hashlib import sha256
import json
from .omega_actual_tower import recover_terms, invcols
from .omega_dataflow_frames import compile_shared, compile_bilinear_phase


def _int(x, n):
    return type(x) is int and 0 <= x < (1 << n)


def _apply(cols, value):
    out = 0
    for i, col in enumerate(cols):
        if value >> i & 1:
            out ^= col
    return out


def _polynomial_product(a, b, polynomial):
    # Deliberately separate carryless convolution and long division from the
    # imported tower construction's reduction-on-each-shift implementation.
    raw = 0
    for i in range(b.bit_length()):
        if b >> i & 1:
            raw ^= a << i
    while raw.bit_length() >= polynomial.bit_length():
        raw ^= polynomial << (raw.bit_length() - polynomial.bit_length())
    return raw


def _irreducible(p, n):
    # Rabin criterion: x^(2^n)=x mod p and gcd(x^(2^(n/q))-x,p)=1
    # for each prime q | n. Checking every proper divisor is equally sound.
    def gcd(a,b):
        while b:
            while a.bit_length() >= b.bit_length():
                a ^= b << (a.bit_length()-b.bit_length())
            a,b=b,a
        return a
    x=2
    for k in range(1,n+1):
        x=_polynomial_product(x,x,p)
        if k<n and n%k==0 and gcd(x^2,p)!=1:
            return False
    return x==2


def canonical_hash(value):
    return sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def _validate(field, tensor):
    n = field.get('degree')
    if n not in (12, 24) or type(field.get('polynomial')) is not int:
        raise ValueError('unsupported field')
    p = field['polynomial']
    if p.bit_length() != n + 1 or p & 1 == 0 or not _irreducible(p,n):
        raise ValueError('invalid modulus')
    cols = tuple(field.get(k) for k in ('left_to_poly', 'right_to_poly', 'poly_to_out'))
    if any(not isinstance(c, (tuple, list)) or len(c) != n or any(not _int(x,n) for x in c) for c in cols):
        raise ValueError('coordinate chart')
    for c in cols:
        invcols(c)
    if len(tensor) != n or any(len(row) != n or any(not _int(x,n) for x in row) for row in tensor):
        raise ValueError('source tensor')
    left, right, out = cols
    for i in range(n):
        for j in range(n):
            if _apply(out, _polynomial_product(left[i], right[j], p)) != tensor[i][j]:
                raise ValueError('source tensor mismatch')
    return n


def _terms_match(n, tensor, terms):
    if any(len(term) != 3 or any(not _int(x,n) or not x for x in term) for term in terms):
        raise ValueError('invalid bilinear form')
    for i in range(n):
        for j in range(n):
            v = 0
            for a,b,c in terms:
                if (a >> i & 1) and (b >> j & 1):
                    v ^= c
            if v != tensor[i][j]:
                raise ValueError('tower tensor mismatch')


def gate_resources(gates, width):
    counts = {op: 0 for op in ('CX', 'CCX', 'CZ')}
    for op,*wires in gates:
        if op not in counts or len(wires) != (3 if op == 'CCX' else 2) or len(set(wires)) != len(wires) or any(type(q) is not int or not 0 <= q < width for q in wires):
            raise ValueError('invalid physical gate')
        counts[op] += 1
    return dict(width=width, scratch=0, cx=counts['CX'], ccx=counts['CCX'], cz=counts['CZ'])


def multiply_xor(field, source_tensor, *, policy='original', seed=0, terms=None):
    """Produce FF mul-xor certificate with REV interface and exact basis bind."""
    n = _validate(field, source_tensor)
    terms = tuple(map(tuple, recover_terms(field) if terms is None else terms))
    _terms_match(n, source_tensor, terms)
    gates = compile_shared(n, n, terms, policy=policy, seed=seed)
    return {'schema':'axiom.ff.mul-xor/v1', 'field':field,
            'source_tensor':source_tensor, 'source_tensor_sha256':canonical_hash(source_tensor),
            'terms':terms, 'gates':gates, 'resources':gate_resources(gates,3*n),
            'interface':{'inputs':['left','right','target'], 'outputs':['left','right','target XOR product'],
                         'bank_width':n, 'scratch':0, 'target_initial_state':'arbitrary'}}


def phase_consumer(field, source_tensor, row):
    """Specialized target-free scalar phase oracle. Not a general multiply.

    Use only if an external dataflow proof admits the phase-only consumer;
    arbitrary target-bank observations cannot be eliminated by this adapter.
    """
    n = _validate(field, source_tensor)
    if not _int(row,n) or row == 0:
        raise ValueError('nonzero phase projection required')
    gates = compile_bilinear_phase(source_tensor,row)
    return {'schema':'axiom.ff.mul-phase/v1', 'field':field,
            'source_tensor':source_tensor, 'source_tensor_sha256':canonical_hash(source_tensor),
            'projection':row,'gates':gates, 'resources':gate_resources(gates,2*n),
            'interface':{'inputs':['left','right'], 'outputs':['left','right'],
                         'bank_width':n, 'scratch':0,
                         'phase':'(-1)^parity(projection & product)',
                         'requires_phase_only_consumer_proof':True}}
