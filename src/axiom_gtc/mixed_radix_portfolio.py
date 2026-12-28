"""Experimental semantic whole-program alternatives for the R19 compiler.

No QEC change. The normalization is independent of the CRT representation.
Bounded truth-table synthesis is admitted only after exact affine checking.
"""
from collections import defaultdict
from dataclasses import dataclass
from .mixed_radix_circuit import Gate, Operation, cancel_gates, metrics


def normalize_operations(compiler, operations):
    """Combine commuting controlled translations modulo N.

    All control wires are unchanged by this instruction language. On invalid
    high-digit encodings the low register translates modulo 2**a, which
    divides N, so the exact padded-subspace semantics are preserved too.
    Adjacent identical diagonal predicates cancel.
    """
    ops=tuple(operations)
    # Validate each item through the existing instruction contract first.
    # No operation is silently dropped because it happens to be malformed.
    for o in ops:
        if o.kind=="add":
            if not (0<=o.control<compiler.controls and
                    0<=o.index<=compiler.a+compiler.w+16):
                raise ValueError("invalid shift")
        elif o.kind=="residue":
            if not 0<=o.index<compiler.q:raise ValueError("invalid residue")
        elif o.kind=="low_phase":
            if not 0<=o.index<compiler.a or not 0<=o.control<compiler.q:
                raise ValueError("invalid low phase")
        elif o.kind=="binary_phase":
            if not 0<=o.index<compiler.n:raise ValueError("invalid binary phase")
        else:raise ValueError("unknown operation")
    out=[];pending=defaultdict(int)
    def flush():
        for ctrl,value in sorted(pending.items()):
            v=value%compiler.modulus
            for j in range(v.bit_length()):
                if v>>j&1:
                    out.append(Operation("add",j,ctrl))
        pending.clear()
    # Normalize until stable: removing cancelling diagonal instructions can
    # expose a new adjacent translation run. Every accepted iteration reduces
    # operation count; equal-length reorderings stop deterministically.
    while True:
        out=[];pending.clear()
        for o in ops:
            if o.kind=="add":
                pending[o.control]=(pending[o.control]+pow(2,o.index,compiler.modulus))%compiler.modulus
            else:
                flush()
                if out and out[-1]==o:out.pop()
                else:out.append(o)
        flush()
        result=tuple(out)
        if len(result)>=len(ops):
            # Canonical binary expansion can sometimes increase the count.
            return result if len(result)==len(ops) else ops
        ops=result


def _phase_monomial(wires,base):
    """Exact phase -1 on a conjunction, using clean scratch only."""
    wires=tuple(wires)
    if not wires:
        return [Gate("Z",(0,)),Gate("X",(0,)),Gate("Z",(0,)),Gate("X",(0,))]
    if len(wires)<=3:
        return [Gate(("","Z","CZ","CCZ")[len(wires)],wires)]
    chain=[Gate("CCX",(wires[0],wires[1],base))]
    for j in range(2,len(wires)-1):
        chain.append(Gate("CCX",(base+j-2,wires[j],base+j-1)))
    return chain+[Gate("CZ",(base+len(wires)-3,wires[-1]))]+chain[::-1]


def affine_signed_synthesis(compiler,operations,*,cap=9):
    """Exact small truth-table synthesis if unsigned permutation is affine.

    The phases may be arbitrary Boolean functions; use an exact ANF. Reject
    a nonaffine map or a table beyond the explicit input-wire limit.
    """
    if type(cap) is not int or not 0<=cap<=12:
        raise ValueError("affine truth-table cap must be an integer in [0,12]")
    n=compiler.base
    if n>cap:
        return None
    table=[compiler.reference(x,operations) for x in range(1<<n)]
    b=table[0][0]
    cols=[table[1<<j][0]^b for j in range(n)]
    for x,(y,_) in enumerate(table):
        check=b
        for j in range(n):
            if x>>j&1:check^=cols[j]
        if check!=y:
            return None
    rows=[sum(((cols[j]>>i)&1)<<j for j in range(n)) for i in range(n)]
    elimination=[]
    for j in range(n):
        pivot=next((i for i in range(j,n) if rows[i]>>j&1),None)
        if pivot is None:
            raise RuntimeError("affine output is not reversible")
        if pivot!=j:
            rows[pivot],rows[j]=rows[j],rows[pivot]
            elimination += [Gate("CX",(pivot,j)),Gate("CX",(j,pivot)),Gate("CX",(pivot,j))]
        for i in range(n):
            if i!=j and rows[i]>>j&1:
                rows[i]^=rows[j]
                elimination.append(Gate("CX",(j,i)))
    assert rows==[1<<j for j in range(n)]
    phase=[int(s<0) for _,s in table]
    for j in range(n):
        for x in range(1<<n):
            if x>>j&1:phase[x]^=phase[x^(1<<j)]
    gates=[]
    for mask,c in enumerate(phase):
        if c:
            gates.extend(_phase_monomial((j for j in range(n) if mask>>j&1),n))
    gates+=elimination[::-1]
    gates += [Gate("X",(j,)) for j in range(n) if b>>j&1]
    return cancel_gates(gates)


@dataclass(frozen=True)
class PortfolioResult:
    route: str
    gates: tuple
    alternatives: dict


def compile_semantic_portfolio(compiler,operations,*,allow_crt=True,affine_cap=9):
    original=tuple(operations)
    normalized=normalize_operations(compiler,original)
    candidates={
        "frozen_binary":compiler.compile(original,"binary"),
        "normalized_binary":compiler.compile(normalized,"binary"),
    }
    direct=affine_signed_synthesis(compiler,original,cap=affine_cap)
    if direct is not None:
        candidates["affine_truth_table"]=direct
    if allow_crt:
        candidates["frozen_r19"]=compiler.compile(original,"adaptive")
        candidates["normalized_r19"]=compiler.compile(normalized,"adaptive")
    key=lambda item:(compiler.cost(item[1]),len(item[1]),metrics(item[1],compiler.base)["logical_depth"])
    route,gates=min(candidates.items(),key=key)
    return PortfolioResult(route,gates,{k:metrics(v,compiler.base) for k,v in candidates.items()})
