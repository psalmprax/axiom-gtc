"""Exact signed Clifford-tableau reconciliation, without dense Hilbert state.

Terminal rolling charts and original Clifford products are composed before
synthesis, not independently materialized. Equality of all signed X/Z
generator images proves equivalence up to global phase. Bounded deterministic
elimination portfolios are not claimed to be minimum-CNOT synthesis.
"""
from .exact_frame_simulator import Pauli
from .exact_symmetry_gate_filter import conjugate_forward
from .pauli_subspace_compiler import _pair_trial,resource_proxy
from .rolling_pauli_frame import _undo,_apply,_depth

CLIFFORD={"H","S","SDG","X","Y","Z","CX","CNOT","CZ","SWAP"}
def identity_tableau(n):
    return tuple(Pauli(1<<i,0) for i in range(n))+tuple(Pauli(0,1<<i) for i in range(n))

def signed_tableau(n,gates):
    if type(n) is not int or not 1<=n<=256:raise ValueError("tableau width")
    rows=identity_tableau(n)
    for k,row in enumerate(gates):
        if k>=100_000 or not row or row[0] not in CLIFFORD:raise ValueError("Clifford circuit")
        op,*w=row
        if len(w)!=(2 if op in ("CX","CNOT","CZ","SWAP") else 1) or any(type(i) is not int or not 0<=i<n for i in w) or len(set(w))!=len(w):raise ValueError("Clifford wires")
        rows=tuple(conjugate_forward(a,op,*w) for a in rows)
    return rows

def _cx_cost(gates):return sum(3 if g[0]=="SWAP" else 1 if g[0] in ("CX","CNOT","CZ") else 0 for g in gates)

def _eliminate_candidate(n,rows,i,reverse=False,mode="cx"):
    z,x=rows[n+i],rows[i]
    P,Q=(x,z) if reverse else (z,x)
    support=P.x|P.z
    roots=[j for j in range(n) if support>>j&1]
    result=[]
    for pivot in roots:
        chart=_pair_trial(P,Q,pivot,n)
        if pivot!=i:chart+=(("SWAP",pivot,i),)
        if reverse:chart+=(("H",i),)
        a,b=_apply(x,chart),_apply(z,chart)
        if a.x!=1<<i or a.z or b.x or b.z!=1<<i or a.p&1 or b.p&1:raise ArithmeticError("pair image")
        if a.p==2 and b.p==2:chart+=(("Y",i),)
        elif a.p==2:chart+=(("Z",i),)
        elif b.p==2:chart+=(("X",i),)
        assert _apply(x,chart)==Pauli(1<<i,0) and _apply(z,chart)==Pauli(0,1<<i)
        cost=(_cx_cost(chart),_depth(chart),len(chart)) if mode=="cx" else (_depth(chart),_cx_cost(chart),len(chart))
        result.append((cost,chart))
    return min(result,key=lambda r:r[0])

def synthesize_signed_tableau(n,tableau,*,order="sparse",mode="cx"):
    if type(n) is not int or not 1<=n<=64 or order not in ("natural","reverse","sparse","dense") or mode not in ("cx","depth"):raise ValueError("synthesis bounds")
    if len(tableau)!=2*n or any(not isinstance(p,Pauli) or p.x>=1<<n or p.z>=1<<n or not p.hermitian() for p in tableau):raise ValueError("tableau")
    # Reject malformed generators before elimination.
    for i,p in enumerate(tableau):
        for j,q in enumerate(tableau):
            if p.anticommutes(q)!=(abs(i-j)==n):raise ValueError("not symplectic")
    rows=tuple(tableau);remaining=set(range(n));out=[]
    while remaining:
        if order=="natural":i=min(remaining)
        elif order=="reverse":i=max(remaining)
        else:
            def weight(i):return (rows[i].x|rows[i].z).bit_count()+(rows[n+i].x|rows[n+i].z).bit_count()
            i=min(remaining,key=lambda j:((weight(j) if order=="sparse" else -weight(j)),j))
        _,chart=min((_eliminate_candidate(n,rows,i,rev,mode) for rev in (False,True)),key=lambda a:a[0])
        rows=tuple(_apply(p,chart) for p in rows)
        out.extend(chart);remaining.remove(i)
        if any(rows[j]!=Pauli(1<<j,0) or rows[n+j]!=Pauli(0,1<<j) for j in range(n) if j not in remaining):raise ArithmeticError("elimination invariant")
    if rows!=identity_tableau(n):raise ArithmeticError("tableau reduction failed")
    candidate=_undo(out)
    if signed_tableau(n,candidate)!=tuple(tableau):raise ArithmeticError("signed tableau certificate")
    return candidate

def reconcile_clifford(n,gates,*,orders=("natural","sparse","reverse"),mode="cx"):
    gates=tuple(gates);target=signed_tableau(n,gates)
    options={"literal":gates}
    active=sorted({w for row in gates for w in row[1:]})
    if len(active)<=64 and len(gates)>1 and active:
        idx={q:i for i,q in enumerate(active)}
        compact=tuple((op,*(idx[w] for w in ws)) for op,*ws in gates)
        small=signed_tableau(len(active),compact)
        for order in orders:
            raw=synthesize_signed_tableau(len(active),small,order=order,mode=mode)
            options[order]=tuple((op,*(active[w] for w in ws)) for op,*ws in raw)
            if signed_tableau(n,options[order])!=target:raise ArithmeticError("embedded signed certificate")
    keys=lambda g:(_cx_cost(g),_depth(g),len(g)) if mode=="cx" else (_depth(g),_cx_cost(g),len(g))
    name,best=min(options.items(),key=lambda item:keys(item[1]))
    return {"gates":best,"route":name,"literal_cx":_cx_cost(gates),"reconciled_cx":_cx_cost(best),"verified_generators":2*n,"proxy":resource_proxy(best),"options":options}
