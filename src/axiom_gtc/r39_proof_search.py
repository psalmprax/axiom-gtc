"""Proof-driven bounded search and exact integer polynomial certificates."""
from functools import lru_cache
import itertools
import numpy as np

def proof_search(candidates,scores,costs,verify,witness_values,budget,frontier=8):
    """Bounded CEGIS: verify one proposal, constrain every survivor on witness.

    verify(i) must return (True,None) or (False,(witness,expected)).
    witness_values(indices,witness) returns exact candidate values only
    for the failed proof's witness. No access to other proof labels.
    """
    if budget<1 or frontier<1:raise ValueError('invalid budget')
    live=set(range(len(candidates)));order=sorted(live,key=lambda i:(scores[i],costs[i],i))
    checks=[];evaluations=0
    for _ in range(budget):
        top=list(itertools.islice((i for i in order if i in live),frontier))
        if not top:break
        i=min(top,key=lambda j:(costs[j],scores[j],j))
        valid,ce=verify(i);live.remove(i)
        if valid:
            checks.append({'candidate':i,'accepted':True,'remaining':len(live)})
            return {'accepted':i,'checks':checks,'witness_evaluations':evaluations}
        witness,expected=ce;ids=sorted(live);v=witness_values(ids,witness)
        if len(v)!=len(ids):raise ValueError('witness evaluator returned wrong count')
        bad=[j for j,z in zip(ids,v) if int(z)!=int(expected)]
        live.difference_update(bad);evaluations+=len(ids)
        checks.append({'candidate':i,'accepted':False,'witness':list(witness),'expected':int(expected),
                       'sieved':len(bad),'remaining':len(live)})
    return {'accepted':None,'checks':checks,'witness_evaluations':evaluations}

def static_search(candidates,scores,costs,verify,budget):
    ids=sorted(range(len(candidates)),key=lambda i:(scores[i],costs[i],i))
    checks=[]
    for i in ids[:budget]:
        valid,ce=verify(i)
        if valid:
            checks.append({'candidate':i,'accepted':True})
            return {'accepted':i,'checks':checks,'witness_evaluations':0}
        witness,expected=ce;checks.append({'candidate':i,'accepted':False,'witness':list(witness),'expected':int(expected)})
    return {'accepted':None,'checks':checks,'witness_evaluations':0}

def polynomial_nodes(e):
    if e[0] in ('v','c'):return (e,)
    return tuple(dict.fromkeys((*polynomial_nodes(e[1]),*polynomial_nodes(e[2]),e)))

def polynomial_cost(e):return sum(x[0] in ('p','s','m') for x in polynomial_nodes(e))
@lru_cache(maxsize=32768)
def polynomial_coefficients(e,n=3):
    op=e[0]
    if op=='v':
        k=tuple(int(i==e[1]) for i in range(n));return ((k,1),)
    if op=='c':return ((tuple([0]*n),e[1]),) if e[1] else ()
    a=dict(polynomial_coefficients(e[1],n));b=dict(polynomial_coefficients(e[2],n));out={}
    if op=='p' or op=='s':
        out=a.copy()
        for k,v in b.items():out[k]=out.get(k,0)+(v if op=='p' else -v)
    elif op=='m':
        for k,v in a.items():
            for j,w in b.items():
                m=tuple(x+y for x,y in zip(k,j));out[m]=out.get(m,0)+v*w
    else:raise ValueError(op)
    return tuple(sorted((k,v) for k,v in out.items() if v))

def polynomial_eval(e,xs):
    """Independent exact AST evaluator using Python integers."""
    xs=np.asarray(xs,dtype=object)
    @lru_cache(None)
    def visit(t):
        op=t[0]
        if op=='v':return xs[:,t[1]]
        if op=='c':return np.full(len(xs),t[1],dtype=object)
        a,b=visit(t[1]),visit(t[2])
        if op=='p':return a+b
        if op=='s':return a-b
        if op=='m':return a*b
        raise ValueError(op)
    return visit(e)

def polynomial_verify(a,b,n=3,cap=100000):
    """Canonical integer equality plus independent degree-grid certificate.

    A multivariate polynomial of individual degrees <=d_i vanishing
    on a Cartesian grid of d_i+1 distinct points is identically zero.
    Refuse oversized grid rather than silently treating a sample as proof.
    """
    c=dict(polynomial_coefficients(a,n));d=dict(polynomial_coefficients(b,n))
    powers=set(c)|set(d);degrees=[max((k[i] for k in powers),default=0) for i in range(n)]
    # For equal coefficient expressions, independently derive degree bound
    # syntactically; cancellation may lower canonical degree.
    def bounds(e):
        op=e[0]
        if op=='c':return (0,)*n
        if op=='v':return tuple(int(i==e[1]) for i in range(n))
        l,r=bounds(e[1]),bounds(e[2])
        return tuple(x+y if op=='m' else max(x,y) for x,y in zip(l,r))
    degrees=[max(x,y,z) for x,y,z in zip(degrees,bounds(a),bounds(b))]
    points=int(np.prod([x+1 for x in degrees],dtype=object))
    if points>cap:raise OverflowError('polynomial degree-grid cap')
    xs=np.array(list(itertools.product(*(range(d+1) for d in degrees))),dtype=object)
    va=polynomial_eval(a,xs);vb=polynomial_eval(b,xs);bad=np.flatnonzero(va!=vb)
    if (c==d)!= (len(bad)==0):raise AssertionError('independent coefficient/grid disagreement')
    if not len(bad):return True,None,{'degree_bounds':degrees,'grid_points':points,'terms':len(c)}
    i=int(bad[0]);return False,(tuple(map(int,xs[i])),int(va[i])),{'degree_bounds':degrees,'grid_points':points,'terms':len(c)}

def monotone_proof_search(candidates,scores,costs,verify,witness_values,budget):
    """Preserve first acceptance vs static ranking; improve verified cost.

    Exact witness pruning never eliminates a valid equivalent, so
    before first incumbent, proof calls cannot exceed static's first
    acceptance rank. The incumbent is never discarded for a worse
    candidate. Empty cheaper-live set proves minimum within this pool.
    """
    if budget<1:raise ValueError('invalid budget')
    live=set(range(len(candidates)));order=sorted(live,key=lambda i:(scores[i],costs[i],i))
    incumbent=None;checks=[];evaluations=0
    for _ in range(budget):
        if incumbent is None:
            i=next((i for i in order if i in live),None)
        else:
            i=min((i for i in live if costs[i]<costs[incumbent]),key=lambda j:(costs[j],scores[j],j),default=None)
        if i is None:break
        valid,ce=verify(i);live.remove(i)
        if valid:
            incumbent=i
            # Non-cheaper candidates can never improve the objective.
            live={j for j in live if costs[j]<costs[i]}
            checks.append({'candidate':i,'accepted':True,'remaining_cheaper':len(live)})
            continue
        witness,expected=ce;ids=sorted(live);v=witness_values(ids,witness)
        if len(v)!=len(ids):raise ValueError('witness evaluator returned wrong count')
        bad=[j for j,z in zip(ids,v) if int(z)!=int(expected)]
        live.difference_update(bad);evaluations+=len(ids)
        checks.append({'candidate':i,'accepted':False,'witness':list(witness),'expected':int(expected),'sieved':len(bad),'remaining':len(live)})
    return {'accepted':incumbent,'checks':checks,'witness_evaluations':evaluations,
            'pool_minimum':incumbent is not None and not any(costs[i]<costs[incumbent] for i in live)}
