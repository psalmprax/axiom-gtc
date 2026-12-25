"""Fixed-affine quotient synthesis for reversible monomial/diagonal circuits.

Maintains a linear (affine) coordinate frame in which source CNOT/SWAP/X
operations are deferred. Each nonlinear update must lie in the initial
affine subspace's tangent space. Compile rank-one transvections and parity
phases directly on the quotient, with no materialized redundant coordinate.
Nested classical guards are supported for diagonal/classical operations only.
No HMR or guarded value-changing operations are accepted.
"""
from __future__ import annotations
from .affine_quotient import echelon,indices,correction

def _dot(a,b):return (a&b).bit_count()&1

def _basis_add(b,v,tag):
    while v:
        p=v.bit_length()-1
        if p in b:
            x,t=b[p];v^=x;tag^=t
        else:
            b[p]=(v,tag);return True
    return False

def _reduce(v,b):
    tag=0
    while v:
        p=v.bit_length()-1
        if p not in b:raise ValueError('vector outside certified span')
        x,t=b[p];v^=x;tag^=t
    return tag

def _gate(op,*q,bit=None,guard=None):return op,tuple(q),bit,guard

def _linear(rows,n):
    """Synthesize invertible affine transform on n physical wires."""
    a=[v&((1<<n)-1) for v in rows];ops=[]
    for j in range(n):
        k=next((i for i in range(j,n) if a[i]>>j&1),None)
        if k is None:raise ValueError('singular output frame')
        if k!=j:a[j],a[k]=a[k],a[j];ops.append(_gate('SWAP',j,k))
        for i in range(n):
            if i!=j and a[i]>>j&1:a[i]^=a[j];ops.append(_gate('CX',j,i))
    return ops[::-1]+[_gate('X',i) for i,v in enumerate(rows) if v>>n&1]

def _parity_basis(forms):
    """In-place materialization of at most three independent parity rows."""
    basis={};rows=[]
    for x in forms:
        if _basis_add(basis,x,1<<len(rows)):rows.append(x)
    coeff=[_reduce(x,basis) for x in forms]
    r=len(rows)
    if not r:return [],[],coeff
    colspace={};piv=[]
    candidates=0
    for x in rows:candidates|=x
    for q in indices(candidates):
        sig=sum(((x>>q)&1)<<i for i,x in enumerate(rows))
        if _basis_add(colspace,sig,0):piv.append(q)
        if len(piv)==r:break
    assert len(piv)==r
    small=[sum(((x>>q)&1)<<j for j,q in enumerate(piv)) for x in rows]
    prep=[]
    for j in range(r):
        k=next(i for i in range(j,r) if small[i]>>j&1)
        if k!=j:small[j],small[k]=small[k],small[j];prep.append(_gate('SWAP',piv[j],piv[k]))
        for i in range(r):
            if i!=j and small[i]>>j&1:
                small[i]^=small[j];prep.append(_gate('CX',piv[j],piv[i]))
    prep.reverse()
    pm=sum(1<<q for q in piv)
    for q,x in zip(piv,rows):
        prep += [_gate('CX',j,q) for j in indices(x&~pm)]
    return piv,prep,coeff

def _product_terms(forms,constants):
    """ANF on a basis of <=3 parity forms; exact Boolean Mobius inversion."""
    piv,prep,coeff=_parity_basis(forms);r=len(piv)
    values=[int(all(_dot(c,x)^b for c,b in zip(coeff,constants))) for x in range(1<<r)]
    for j in range(r):
        for x in range(1<<r):
            if x>>j&1:values[x]^=values[x^(1<<j)]
    return prep,[tuple(piv[j] for j in indices(x)) for x,v in enumerate(values) if v]

def _phase(forms,constants,guard):
    prep,terms=_product_terms(forms,constants)
    core=[_gate(('NEG','Z','CZ','CCZ')[len(q)],*q,guard=guard) for q in terms]
    return prep+core+prep[::-1]

def _transvection(a,b,ca,cb,v):
    if not v or _dot(a,v) or _dot(b,v):raise ValueError('invalid transvection')
    t=next(indices(v));rest=v^(1<<t)
    fan=[_gate('CX',t,j) for j in indices(rest)]
    a^=(_dot(a,rest)<<t);b^=(_dot(b,rest)<<t)
    assert not (a|b)>>t&1
    prep,terms=_product_terms([a,b],[ca,cb])
    core=[_gate(('X','CX','CCX')[len(q)],*q,t) for q in terms]
    return fan+prep+core+prep[::-1]+fan[::-1]

def compile_fixed_affine(n,initial_rows,operations):
    """Return exact circuit, input/output adapters, frame proof events.

    Initial rows are independent affine zero equations on n original wires.
    Source operations must preserve the affine tangent space; source diagonal
    guard stack is preserved. Returned reduced width is exactly n-rank.
    """
    if n<1:raise ValueError('n must be positive')
    init=echelon(n,list(initial_rows));C=1<<n
    free=[q for q in range(n) if q not in init];w=len(free)
    mp={q:i for i,q in enumerate(free)}
    def project(x):return sum(1<<mp[q] for q in indices(x&(C-1)) if q in mp)
    E=[1<<mp[q] if q in mp else project(init[q]) for q in range(n)]
    const=[(init.get(q,0)>>n)&1 for q in range(n)]
    G=[1<<q for q in range(n)]
    full={q:q for q in range(n)}
    encode=[g for q,r in init.items() for g in correction(n,q,r,full)]
    emitted=[];events=[];depth=0
    arity={'X':1,'CX':2,'SWAP':2,'CCX':3,'NEG':0,'Z':1,'CZ':2,'CCZ':3,
           'BIT_STORE0':0,'BIT_STORE1':0,'BIT_INVERT':0,'PUSH_CONDITION':0,'POP_CONDITION':0}
    for op,q,bit,guard in operations:
        if op not in arity or len(q)!=arity[op] or len(set(q))!=len(q) or any(not 0<=x<n for x in q):
            raise ValueError(f'Unsupported or malformed gate: {(op,q,bit,guard)}')
        if (op.startswith('BIT_'))!=(bit is not None):raise ValueError('classical destination mismatch')
        if bit is not None and bit<0 or guard is not None and guard<0:raise ValueError('negative classical index')
        conditional=depth>0 or guard is not None
        if op in ('CX','SWAP','X','CCX') and conditional:raise ValueError('guarded value update')
        if op=='PUSH_CONDITION' and guard is None:raise ValueError('missing push guard')
        if op=='POP_CONDITION' and (not depth or guard is not None):raise ValueError('malformed pop')
        g0=len(emitted);direction=None
        if op=='CX':
            a,b=q;E[b]^=E[a];const[b]^=const[a];G[a]^=G[b]
        elif op=='SWAP':
            a,b=q;E[a],E[b]=E[b],E[a];const[a],const[b]=const[b],const[a];G[a],G[b]=G[b],G[a]
        elif op=='X':const[q[0]]^=1
        elif op=='CCX':
            a,b,t=q;direction=project(G[t])
            if not direction or any(_dot(row,direction)!=(j==t) for j,row in enumerate(E)):
                raise ValueError('nonlinear update escapes the fixed quotient')
            emitted+=_transvection(E[a],E[b],const[a],const[b],direction)
        elif op in ('NEG','Z','CZ','CCZ'):
            emitted+=_phase([E[j] for j in q],[const[j] for j in q],guard)
        else:
            emitted.append(_gate(op,*q,bit=bit,guard=guard))
            if op=='PUSH_CONDITION':depth+=1
            if op=='POP_CONDITION':depth-=1
        if op not in ('CX','SWAP','X'):
            events.append([g0,len(emitted),hex(direction) if direction is not None else None])
    if depth:raise ValueError('unbalanced source guards')
    # Select independent final coordinates. Express the omitted coordinates
    # as affine equations in final physical data and restore at the interface.
    basis={};kept=[]
    for q,row in enumerate(E):
        if _basis_add(basis,row,1<<len(kept)):kept.append(q)
    if len(kept)!=w:raise ValueError('invalid terminal rank')
    out_rows=[E[q]|(const[q]<<w) for q in kept]
    finish=_linear(out_rows,w)
    final={}
    output_const=sum(const[t]<<i for i,t in enumerate(kept))
    kept_set=set(kept)
    for q in range(n):
        if q in kept_set:continue
        coeff=_reduce(E[q],basis)
        rhs=const[q]^_dot(coeff,output_const)
        final[q]=(1<<q)|sum(1<<kept[i] for i in indices(coeff))|(rhs<<n)
    decode=[g for q,row in final.items() for g in correction(n,q,row,full)]
    return {'width':w,'input_physical_to_original':free,'output_physical_to_original':kept,
            'initial_constraints':init,'final_constraints':final,
            'encode':encode,'decode':decode,'operations':emitted+finish,
            'events':events,'final_offset':len(emitted)}
