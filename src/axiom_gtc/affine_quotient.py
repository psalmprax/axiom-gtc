"""Proof-producing adaptive affine quotient compiler for reversible bit gates.

An affine constraint is an integer bit mask on n coordinates with bit n
representing the constant. Every row evaluates to zero on the legal input
subspace. HMR resets its target; guarded operations conservatively discard
potentially invalidated constraints. The returned local program uses only the
original non-Clifford gates and reversible affine frame adapters.

Supported gate tuple: (opcode, quantum_operands, classical_destination,
                     optional_inline_classical_guard).
Nested guard blocks and arbitrary non-monomial gates are deliberately rejected.
"""
from __future__ import annotations
import heapq

def indices(x):
    while x:
        t = x & -x
        yield t.bit_length() - 1
        x ^= t

def project(rows, q):
    """Retain the exact kernel of the target coefficient."""
    t = 1 << q
    pick = next((x for x in rows if x & t), 0)
    if not pick:
        return rows.copy()
    return [x ^ (pick if x & t else 0) for x in rows if x != pick]

def transfer(n, rows, op, q, guard):
    cond = guard is not None
    c = 1 << n
    if op == 'X':
        return project(rows, q[0]) if cond else [r ^ (c if r >> q[0] & 1 else 0) for r in rows]
    if op == 'CX':
        return project(rows, q[1]) if cond else [r ^ (1 << q[0] if r >> q[1] & 1 else 0) for r in rows]
    if op == 'CCX':
        return project(rows, q[2])
    if op == 'SWAP':
        if cond:
            return project(project(rows, q[0]), q[1])
        m = (1 << q[0]) | (1 << q[1])
        return [r ^ (m if (r & m).bit_count() == 1 else 0) for r in rows]
    if op == 'CSWAP':
        return project(project(rows, q[1]), q[2])
    if op == 'HMR':
        r = project(rows, q[0])
        return r if cond else r + [1 << q[0]]
    if op not in ('NEG','Z','CZ','CCZ','BIT_STORE0','BIT_STORE1','BIT_INVERT'):
        raise ValueError(f'Unsupported operation: {op}')
    return rows.copy()

def echelon(n, rows, preferred=(), finish=True):
    """Gauss-Jordan with a caller-selected pivot priority."""
    pending = list(rows)
    out = {}
    def pivot(q):
        t = 1 << q
        k = next((i for i, r in enumerate(pending) if r & t), None)
        if k is None:
            return
        row = pending.pop(k)
        for i, r in enumerate(pending):
            if r & t:
                pending[i] ^= row
        for a, r in out.items():
            if r & t:
                out[a] ^= row
        out[q] = row
    for q in preferred:
        if not pending:
            break
        pivot(q)
    if finish:
        while pending:
            t = pending[0] & ((1 << n) - 1)
            if not t:
                raise ValueError('Input equations must be independent and consistent')
            pivot(t.bit_length() - 1)
    return out

def correction(n, q, row, layout):
    if not row >> q & 1:
        raise ValueError('missing pivot')
    output = [('X', (layout[q],), None, None)] if row >> n & 1 else []
    output += [('CX', (layout[x], layout[q]), None, None)
               for x in indices((row & ((1 << n) - 1)) ^ (1 << q))]
    return output

def compile_affine_window(n, rows, operations):
    """Return local circuit, adapters, logical interface and replay certificate.

    Caller must independently establish the initial affine constraints; the
    compiler does not assume that arbitrary external inputs satisfy them.
    Circuit width is the peak number of materialized physical coordinates.
    """
    if n < 1:
        raise ValueError('n must be positive')
    rows = list(rows)
    if any(r <= 0 or r >> (n + 1) for r in rows):
        raise ValueError('invalid affine constraint')
    basis = echelon(n, rows)
    full = {q:q for q in range(n)}
    initial_constraints = basis.copy()
    encode = [g for q,r in basis.items() for g in correction(n,q,r,full)]
    initial = [q for q in range(n) if q not in basis]
    loc = {q:i for i,q in enumerate(initial)}
    free = []
    width = len(initial)
    min_rank = len(basis)
    out = []
    trace = []
    materializations = 0
    arity = {'NEG':0,'Z':1,'X':1,'CZ':2,'CX':2,'SWAP':2,'CCZ':3,'CCX':3,
             'CSWAP':3,'HMR':1,'BIT_STORE0':0,'BIT_STORE1':0,'BIT_INVERT':0}
    for op,q,bit,cond in operations:
        if (op not in arity or len(q)!=arity[op] or len(set(q))!=len(q)
                or any(not 0<=x<n for x in q)
                or ((op=='HMR' or op.startswith('BIT_')) != (bit is not None))
                or (bit is not None and bit < 0) or (cond is not None and cond < 0)):
            raise ValueError(f'Unsupported or malformed gate: {(op,q,bit,cond)}')
        after = transfer(n, list(basis.values()), op, q, cond)
        absent = set(basis)
        stable = echelon(n, after, sorted(absent-set(q)), False)
        need = sorted(absent-set(stable))
        before_ops = []
        materialized = []
        released = []
        for x in need:
            if free:
                s = heapq.heappop(free)
            else:
                s = width
                width += 1
            loc[x] = s
            materialized.append([x,s,hex(basis[x])])
            before_ops += correction(n,x,basis[x],loc)
        actual = (op,tuple(loc[x] for x in q),bit,cond)
        after_basis = echelon(n, after, sorted(stable))
        assert set(stable) <= set(after_basis)
        cleanup = []
        for x,row in after_basis.items():
            if x not in loc:
                continue
            cleanup += correction(n,x,row,loc)
            released.append([x,loc[x],hex(row)])
            heapq.heappush(free,loc.pop(x))
        assert len(loc)+len(after_basis)==n and not set(loc)&set(after_basis)
        assert len(loc)+len(free)==width
        trace.append([materialized,released])
        out += before_ops+[actual]+cleanup
        min_rank=min(min_rank,len(after_basis))
        materializations+=len(need)
        basis=after_basis
    final=[None]*width
    for q,p in loc.items():
        final[p]=q
    decode=[g for q,row in basis.items() for g in correction(n,q,row,full)]
    return dict(width=width,min_affine_rank=min_rank,encode=encode,decode=decode,
                operations=out,trace=trace,materializations=materializations,
                input_physical_to_original=initial+[None]*(width-len(initial)),
                output_physical_to_original=final,
                initial_constraints=initial_constraints,final_constraints=basis)
