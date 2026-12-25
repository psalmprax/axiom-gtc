"""Scratch-free joint quadratic boundary reconstruction.

For each Boolean quadratic polynomial, eliminate a nonzero polar pair
(a,b). The pair and its incident edges are represented by one product of
linear forms, synthesized with reversible control parity conjugation.
This realizes rank(B)/2 Toffolis for a single quadratic function in the
declared XOR-of-products representation. Several functions can additionally
share monomials/products via reversible output-basis changes.
"""
from .omega_virtual_coordinate import Unsupported,mul,ids
from .omega_chart_compiler import cost

def gate(o,*q):return o,tuple(q),None,None

def factors(poly):
    p=frozenset(poly);out=[]
    if any(m.bit_count()>2 for m in p):raise Unsupported('nonquadratic boundary')
    while True:
        edge=next((m for m in sorted(p) if m.bit_count()==2),None)
        if edge is None:break
        a,b=tuple(ids(edge));A=1<<a;B=1<<b
        # a * neighbors(a) + b * neighbors(b); cross term removed below.
        l=frozenset((A,))|frozenset(m^B for m in p if m.bit_count()==2 and m&B and m!=edge)
        r=frozenset((B,))|frozenset(m^A for m in p if m.bit_count()==2 and m&A and m!=edge)
        product=mul(l,r,4096);p=p^product
        if any(m.bit_count()==2 and m&edge for m in p):raise RuntimeError('polar elimination')
        out.append((a,b,l,r))
    return out,p

def single(poly,t):
    fac,linear=factors(poly);ops=[]
    for a,b,l,r in fac:
        # l includes a with coefficient one, never b; r includes b, never a.
        enc=[gate('CX',m.bit_length()-1,a) for m in sorted(l) if m!=1<<a]
        enc+=[gate('CX',m.bit_length()-1,b) for m in sorted(r) if m!=1<<b]
        ops.extend(enc+[gate('CCX',a,b,t)]+enc[::-1])
    ops.extend(gate('X',t) if not m else gate('CX',m.bit_length()-1,t) for m in sorted(linear))
    return ops

def monomial_shared(p):
    # For every distinct quadratic monomial, accumulate the same product on
    # multiple outputs using reversible fanout conjugation around one CCX.
    out=[];columns={}
    for q,f in sorted(p.items()):
        for m in f:
            if m.bit_count()==2:columns.setdefault(m,[]).append(q)
            else:out.append(gate('CX',m.bit_length()-1,q) if m else gate('X',q))
    for m,ts in sorted(columns.items()):
        a,b=tuple(ids(m));t=ts[0]
        fan=[gate('CX',t,q) for q in ts[1:]]
        out.extend(fan+[gate('CCX',a,b,t)]+fan[::-1])
    return out

def synthesize_decoder(relations,*,max_rounds=4,zero_targets=True):
    p={q:frozenset(f) for q,f in relations.items()}
    omitted=set(p)
    if any(m.bit_count()>2 or any(v in omitted for v in ids(m)) for f in p.values() for m in f):raise Unsupported('nonquadratic or cyclic boundary')
    if not 0<=max_rounds<=16:raise ValueError('round bound')
    def form(p):
        return min(([g for q,f in sorted(p.items()) for g in single(f,q)],monomial_shared(p)),key=lambda z:(cost(z),len(z)))
    best=form(p);trace=[];cur=dict(p);basis_ops=[]
    # Greedy exact output row elimination, accepting only reductions in
    # reconstructed Toffoli count after restoring the old basis.
    for _ in range(max_rounds):
        choice=None
        for a,b in [(a,b) for a in cur for b in cur if a!=b]:
            trial=dict(cur);trial[b]^=trial[a]
            enc=basis_ops+[gate('CX',a,b)]
            candidate=([] if zero_targets else enc)+form(trial)+enc[::-1]
            metric=(cost(candidate),len(candidate))
            if metric<(cost(best),len(best)) and (choice is None or metric<choice[0]):choice=(metric,trial,enc,candidate,(a,b))
        if choice is None:break
        _,cur,basis_ops,best,step=choice;trace.append(step)
    return {'operations':best,'costed':cost(best),'naive_costed':sum(m.bit_count()==2 for f in p.values() for m in f),'basis_changes':trace}
