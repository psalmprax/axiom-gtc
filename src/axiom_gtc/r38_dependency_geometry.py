"""Finite learned stochastic expression-DAG semantics; exact bounded elimination.

This is conditional stochastic inference, not physical quantum amplitudes.
The kernel originates from learned logits, and no arithmetic truth table
enters these functions. Candidate equivalence is a separate operation.
"""
from functools import lru_cache
import numpy as np

OPS = 'xaonps'
def expr(op, left, right): return (op, left, right)
def var(i): return ('v', i)
def const(i): return ('c', i)

@lru_cache(maxsize=16384)
def descendants(e):
    if e[0] in ('v','c'): return (e,)
    return tuple(dict.fromkeys((*descendants(e[1]), *descendants(e[2]), e)))

def cost(e): return sum(x[0] in OPS for x in descendants(e))
def depth(e): return 0 if e[0] in ('v','c') else 1+max(depth(e[1]),depth(e[2]))

def _value(e, xs):
    if e[0]=='v': return xs[:,e[1]]
    if e[0]=='c': return np.full(len(xs),e[1],dtype=np.int64)
    raise ValueError(e)

def independent_marginals(e, xs, kernel):
    """Tree semantics: each incoming marginal treated independently."""
    @lru_cache(None)
    def get(x):
        if x[0] not in OPS:return np.eye(8)[_value(x,xs)]
        return np.einsum('bi,bj,ijk->bk',get(x[1]),get(x[2]),kernel[OPS.index(x[0])], optimize=True)
    return get(e)

def factor_marginals(e, xs, kernel, cap=32768, stats=None):
    """Exact marginal of a learned DAG with one latent output per unique node.

    Eliminate each non-root variable once; refuse wider intermediate scopes.
    cap counts entries per batch element (batch memory scales by len(xs)).
    """
    xs=np.asarray(xs,dtype=np.int64)
    if e[0] not in OPS: return np.eye(8)[_value(e,xs)]
    return _factor_distribution((e,),xs,kernel,cap,stats)

def _factor_distribution(roots,xs,kernel,cap=32768,stats=None):
    nodes=[x for x in dict.fromkeys(y for e in roots for y in descendants(e)) if x[0] in OPS]
    ids={x:i for i,x in enumerate(nodes)}; factors=[]
    for node in nodes:
        op,l,r=node; k=kernel[OPS.index(op)]; idx=ids[node]
        scope=tuple(sorted(set([ids[x] for x in (l,r) if x in ids]+[idx])))
        if 8**len(scope)>cap: raise OverflowError('factor cap')
        nd=len(scope)
        def index(x):
            if x in ids:
                shape=[1]*(nd+1);shape[scope.index(ids[x])+1]=8
                return np.arange(8).reshape(shape)
            return _value(x,xs).reshape((len(xs),)+(1,)*nd)
        val=np.broadcast_to(k[index(l),index(r),index(node)],(len(xs),)+(8,)*nd)
        factors.append((scope,val))
    root=tuple(ids[e] for e in roots); pending=set(ids.values())-set(root); peak=max(8**len(s) for s,v in factors)
    def union(scopes):return tuple(sorted(set().union(*scopes)))
    def join(group):
        nonlocal peak
        scope=union([s for s,v in group]); n=8**len(scope); peak=max(peak,n)
        if n>cap:raise OverflowError('factor cap')
        out=np.ones((len(xs),)+(8,)*len(scope),dtype=float)
        for s,v in group:
            shape=[len(xs)]+[8 if i in s else 1 for i in scope]
            out*=v.reshape(shape)
        return scope,out
    while pending:
        i=min(pending,key=lambda i:(len(union([s for s,v in factors if i in s])),i))
        group=[(s,v) for s,v in factors if i in s]; factors=[(s,v) for s,v in factors if i not in s]
        s,a=join(group);axis=s.index(i)+1
        factors.append((tuple(j for j in s if j!=i),a.sum(axis=axis)));pending.remove(i)
    s,p=join(factors)
    assert set(s)==set(root)
    p=p.transpose((0,)+tuple(s.index(i)+1 for i in root))
    assert np.max(np.abs(p.reshape(len(xs),-1).sum(1)-1))<1e-10
    if stats is not None:stats['peak_entries_per_assignment']=peak
    return p

def joint_marginals(left,right,xs,kernel,cap=32768):
    """Dependency-aware joint law for all six candidate operations at once."""
    xs=np.asarray(xs,dtype=np.int64)
    if left==right:
        p=factor_marginals(left,xs,kernel,cap)
        return p[:,:,None]*np.eye(8)[None,:,:]
    left_nodes={x for x in descendants(left) if x[0] in OPS}
    right_nodes={x for x in descendants(right) if x[0] in OPS}
    if not left_nodes&right_nodes:
        l=factor_marginals(left,xs,kernel,cap);r=factor_marginals(right,xs,kernel,cap)
        return l[:,:,None]*r[:,None,:]
    return _factor_distribution((left,right),xs,kernel,cap)

def shared_candidate_marginals(candidates,xs,kernel,cap=32768):
    """Cache joint operand geometry for a whole grammar candidate batch.

    Identity already present as an operand descendant is a subtle case:
    that candidate is itself an existing DAG node. Its marginal remains
    the existing node, not an independently sampled second instance.
    Because expressions are finite acyclic terms, its own parents cannot
    contain it, so contracting their joint law is equivalent.
    """
    @lru_cache(None)
    def joint(l,r):
        return np.einsum('bij,oijk->obk',joint_marginals(l,r,xs,kernel,cap),kernel,optimize=True)
    for candidate in candidates:
        if candidate[0] not in OPS:yield np.eye(8)[_value(candidate,xs)]
        else:
            o,l,r=candidate;yield joint(l,r)[OPS.index(o)]

def latent_reference(e, xs, kernel):
    """Small sanity oracle, explicitly enumerate every latent assignment."""
    from itertools import product
    nodes=[x for x in descendants(e) if x[0] in OPS]
    if len(nodes)>4:raise OverflowError
    if not nodes:return np.eye(8)[_value(e,xs)]
    out=np.zeros((len(xs),8));index={x:i for i,x in enumerate(nodes)}
    for vals in product(range(8),repeat=len(nodes)):
        p=np.ones(len(xs))
        for x,z in zip(nodes,vals):
            def v(t):return vals[index[t]] if t in index else _value(t,xs)
            p*=kernel[OPS.index(x[0]),v(x[1]),v(x[2]),z]
        out[:,vals[-1]]+=p
    return out

def verify_values(e, xs):
    """Separate exact evaluator; never imported by stochastic factor semantics."""
    @lru_cache(None)
    def visit(x):
        if x[0] not in OPS:return _value(x,xs)
        l,r=visit(x[1]),visit(x[2]);op=x[0]
        if op=='x':return l^r
        if op=='a':return l&r
        if op=='o':return l|r
        if op=='n':return 7^(l^r)
        if op=='p':return (l+r)%8
        if op=='s':return (l-r)%8
        raise ValueError(op)
    return visit(e)

def ripple_word(e, xs):
    """Independent bit-by-bit arithmetic reference used to audit verifier."""
    @lru_cache(None)
    def visit(x):
        if x[0] not in OPS:return [(_value(x,xs)>>k)&1 for k in (0,1,2)]
        a,b=visit(x[1]),visit(x[2]);op=x[0]
        if op=='x':return [(i+j)%2 for i,j in zip(a,b)]
        if op=='a':return [i*j for i,j in zip(a,b)]
        if op=='o':return [np.minimum(1,i+j) for i,j in zip(a,b)]
        if op=='n':return [1-(i+j)%2 for i,j in zip(a,b)]
        carry=0
        if op=='s':b=[1-i for i in b];carry=1
        out=[]
        for i,j in zip(a,b):
            s=i+j+carry;out.append(s%2);carry=s//2
        return out
    a,b,c=visit(e);return a+2*b+4*c

def certify(original,candidate,xs):
    a=verify_values(original,xs);b=verify_values(candidate,xs);bad=np.flatnonzero(a!=b)
    if len(bad):
        i=int(bad[0]);return False,{'inputs':xs[i].tolist(),'original':int(a[i]),'candidate':int(b[i])}
    return True,None

def cached_shared_candidate_marginals(candidates,xs,kernel,cap=32768):
    """Reuse exact single-node and normalized-order pair geometry."""
    xs=np.asarray(xs,dtype=np.int64)
    @lru_cache(None)
    def single(x):return factor_marginals(x,xs,kernel,cap)
    @lru_cache(None)
    def internal(x):return frozenset(y for y in descendants(x) if y[0] in OPS)
    @lru_cache(None)
    def canonical_pair(l,r):
        if l==r:return single(l)[:,:,None]*np.eye(8)[None,:,:]
        if not internal(l)&internal(r):return single(l)[:,:,None]*single(r)[:,None,:]
        return _factor_distribution((l,r),xs,kernel,cap)
    @lru_cache(None)
    def all_ops(l,r):
        if repr(l)<=repr(r):p=canonical_pair(l,r)
        else:p=canonical_pair(r,l).transpose(0,2,1)
        return np.einsum('bij,oijk->obk',p,kernel,optimize=True)
    for candidate in candidates:
        if candidate[0] not in OPS:yield single(candidate)
        else:
            o,l,r=candidate;yield all_ops(l,r)[OPS.index(o)]
