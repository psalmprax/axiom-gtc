"""Adaptive rank-preserving quotient with in-place pivot exchange.

Rather than defer the entire source Clifford frame, maintain a distinguished
set of represented logical coordinates and affine expressions for omitted
coordinates. A linear gate that makes the current basis singular triggers
an exact pivot exchange. This never requires an additional physical wire.
Nested guards on diagonal/classical instructions are preserved.
"""
from __future__ import annotations
from .affine_quotient import echelon,indices,correction
from .fixed_affine_quotient import _gate,_phase,_transvection

def compile_adaptive_affine(n,initial_rows,operations):
    if n<1:raise ValueError('invalid width')
    initial=echelon(n,list(initial_rows));C=1<<n
    free=[q for q in range(n) if q not in initial];w=len(free);K=1<<w
    loc={q:i for i,q in enumerate(free)}
    initial_loc=loc.copy()
    omit={q:sum(1<<loc[j] for j in indices((r&(C-1))^(1<<q)))|(((r>>n)&1)<<w) for q,r in initial.items()}
    def expr(q):return 1<<loc[q] if q in loc else omit[q]
    def change_slot(s,row):
        if not row>>s&1:raise ValueError('singular slot replacement')
        diff=row^(1<<s)
        for q,x in omit.items():
            if x>>s&1:omit[q]=x^diff
        return [_gate('CX',j,s) for j in indices(diff&(K-1))]+([_gate('X',s)] if diff&K else [])
    full={q:q for q in range(n)}
    encode=[g for q,r in initial.items() for g in correction(n,q,r,full)]
    emitted=[];trace=[];depth=0;exchanges=0
    arity={'X':1,'CX':2,'SWAP':2,'CCX':3,'NEG':0,'Z':1,'CZ':2,'CCZ':3,
           'BIT_STORE0':0,'BIT_STORE1':0,'BIT_INVERT':0,'PUSH_CONDITION':0,'POP_CONDITION':0}
    for op,q,bit,guard in operations:
        if op not in arity or len(q)!=arity[op] or len(set(q))!=len(q) or any(not 0<=x<n for x in q):
            raise ValueError(f'Unsupported or malformed gate: {(op,q,bit,guard)}')
        if (op.startswith('BIT_'))!=(bit is not None):raise ValueError('classical destination mismatch')
        if bit is not None and bit<0 or guard is not None and guard<0:raise ValueError('negative classical index')
        if op in ('CX','SWAP','X','CCX') and (depth or guard is not None):raise ValueError('guarded value update')
        if op=='PUSH_CONDITION' and guard is None:raise ValueError('missing push guard')
        if op=='POP_CONDITION' and (not depth or guard is not None):raise ValueError('malformed pop')
        exchange=None
        if op=='CX':
            a,t=q;row=expr(a)^expr(t)
            if t not in loc:omit[t]=row
            else:
                s=loc[t]
                if row>>s&1:emitted+=change_slot(s,row)
                else:
                    # Choose another source coordinate spanning the lost
                    # direction. Minimum parity length is an exact local cost.
                    candidates=[(v.bit_count(),k) for k,v in omit.items() if v>>s&1]
                    if not candidates:raise ValueError('no independent exchange coordinate')
                    _,k=min(candidates)
                    new=omit.pop(k);del loc[t];loc[k]=s;omit[t]=row
                    emitted+=change_slot(s,new);exchange=k;exchanges+=1
        elif op=='X':
            t=q[0]
            if t in loc:emitted+=change_slot(loc[t],(1<<loc[t])|K)
            else:omit[t]^=K
        elif op=='SWAP':
            a,b=q
            if a in loc and b in loc:loc[a],loc[b]=loc[b],loc[a]
            elif a not in loc and b not in loc:omit[a],omit[b]=omit[b],omit[a]
            else:
                if a not in loc:a,b=b,a
                loc[b]=loc.pop(a);omit[a]=omit.pop(b)
        elif op=='CCX':
            a,b,t=q
            if t not in loc:raise ValueError('nonlinear update escapes the fixed quotient')
            s=loc[t]
            if any(v>>s&1 for v in omit.values()):raise ValueError('nonlinear update escapes the fixed quotient')
            aa,bb=expr(a),expr(b)
            emitted+=_transvection(aa&(K-1),bb&(K-1),aa>>w,bb>>w,1<<s)
        elif op in ('NEG','Z','CZ','CCZ'):
            rs=[expr(j) for j in q]
            emitted+=_phase([r&(K-1) for r in rs],[r>>w for r in rs],guard)
        else:
            emitted.append(_gate(op,*q,bit=bit,guard=guard))
            if op=='PUSH_CONDITION':depth+=1
            if op=='POP_CONDITION':depth-=1
        trace.append([len(emitted),exchange])
    if depth:raise ValueError('unbalanced source guards')
    output=[None]*w
    for q,s in loc.items():output[s]=q
    assert None not in output
    final={q:(1<<q)|sum(1<<output[s] for s in indices(v&(K-1)))|((v>>w)<<n) for q,v in omit.items()}
    decode=[g for q,r in final.items() for g in correction(n,q,r,full)]
    return dict(width=w,input_physical_to_original=free,output_physical_to_original=output,
                initial_constraints=initial,final_constraints=final,encode=encode,decode=decode,
                operations=emitted,trace=trace,pivot_exchanges=exchanges)
