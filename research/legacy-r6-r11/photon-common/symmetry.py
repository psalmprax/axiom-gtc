"""Discover exact monomial optical symmetries from actual layered gates."""
from collections import deque
from dataclasses import dataclass
from math import prod
from frontier import GI,as_gi,Network,H,C,fprod,norm2

ROOTS=(GI(1),GI(0,1),GI(-1),GI(0,-1))

def compose(p,q):return tuple(p[q[i]] for i in range(len(p)))

def matching_permutation(layer,m):
    p=list(range(m))
    for a,b,_ in layer:p[a]=b;p[b]=a
    return tuple(p)

def candidate_group(layers,m,cap=256):
    """Bounded closure of actual layer matchings, with explicit truncation."""
    if type(cap) is not int or cap<1:raise ValueError("positive group cap required")
    identity=tuple(range(m));gens=tuple(dict.fromkeys(matching_permutation(l,m) for l in layers))
    order=[identity];seen={identity};todo=deque(order)
    while todo:
        p=todo.popleft()
        for g in gens:
            q=compose(g,p)
            if q in seen:continue
            if len(seen)>=cap:return order,True
            seen.add(q);order.append(q);todo.append(q)
    return order,False

def transfer(layers,m):
    """Exact unnormalized composed optical matrix, sparse row updates per layer."""
    a=[[GI(int(i==j)) for j in range(m)] for i in range(m)]
    for layer in layers:
        b=[None]*m
        for i,j,g in layer:
            b[i]=[as_gi(g[0][0])*x+as_gi(g[0][1])*y for x,y in zip(a[i],a[j])]
            b[j]=[as_gi(g[1][0])*x+as_gi(g[1][1])*y for x,y in zip(a[i],a[j])]
        a=b
    return tuple(map(tuple,a))

def full_components(a):
    """Bipartite connectivity of composed single-photon transfer."""
    m=len(a);seen=set();count=0
    for j in range(m):
        if j in seen:continue
        count+=1;todo=[j]
        while todo:
            c=todo.pop()
            if c in seen:continue
            seen.add(c)
            for i in range(m):
                if a[i][c]:todo.extend(k for k in range(m) if a[i][k] and k not in seen)
    return count

@dataclass(frozen=True)
class Symmetry:
    input_perm:tuple
    output_perm:tuple
    phase_exponents:tuple # M|j> = i^phase[j] |output_perm[j]>
    def character(self,q):
        return sum(n*p for n,p in zip(q,self.phase_exponents))%4
    def transform(self,q):
        out=[0]*len(q)
        for j,k in enumerate(self.output_perm):out[k]=q[j]
        return tuple(out)
    def suppresses(self,q):
        return self.transform(q)==tuple(q) and self.character(q)!=0

def discover(net,cap=256):
    """A P = M A, where M monomial with fourth-root phases; no labels assumed."""
    a=transfer(net.layers,net.m);candidates,truncated=candidate_group(net.layers,net.m,cap)
    # Orthogonal nonzero rows cannot be proportional; injective row lookup.
    lookup={}
    for s,row in enumerate(a):
        for p,phase in enumerate(ROOTS):
            key=tuple(phase*x for x in row)
            if key in lookup:raise ValueError("noninjective phase row lookup")
            lookup[key]=(s,p)
    admitted=[];invariant=[];rejected=0
    for perm in candidates:
        if any(net.inputs[j]!=net.inputs[perm[j]] for j in range(net.m)):continue
        invariant.append(perm)
        rows=[lookup.get(tuple(row[j] for j in perm)) for row in a]
        if any(x is None for x in rows) or len({x[0] for x in rows})!=net.m:
            rejected+=1;continue
        out=[0]*net.m;ph=[0]*net.m
        for r,(s,p) in enumerate(rows):out[s]=r;ph[s]=p
        if perm==tuple(range(net.m)):continue
        admitted.append(Symmetry(perm,tuple(out),tuple(ph)))
    return a,tuple(admitted),dict(candidate_count=len(candidates),invariant_candidates=len(invariant),admitted_nonidentity=len(admitted),rejected_invariant_candidates=rejected,truncated=truncated,transfer_components=full_components(a))

def suppressor(symmetries,q):
    # Diagonal cases are cheap; non-diagonal require occupation invariance.
    return next((s for s in symmetries if s.suppresses(q)),None)

def permanent_dp(a,inputs,q):
    """Independent of frontier contraction; exact labelled-slot subset DP."""
    cols=[j for j,n in enumerate(inputs) for _ in range(n)]
    rows=[i for i,n in enumerate(q) for _ in range(n)]
    if len(cols)!=len(rows) or len(cols)>14:raise ValueError("photon count/DP cap")
    state={0:GI(1)}
    for r in rows:
        nxt={}
        for mask,c in state.items():
            for j,col in enumerate(cols):
                if not(mask>>j&1):
                    k=mask|(1<<j);nxt[k]=nxt.get(k,GI(0))+c*a[r][col]
        state={k:v for k,v in nxt.items() if v}
    # Repeated output labels create q! copies in permanent; frontier returns
    # coefficient of the unnormalized creation polynomial.
    p=state.get((1<<len(cols))-1,GI(0));den=fprod(q)
    if p.re%den or p.im%den:raise ArithmeticError("nonintegral coefficient")
    return GI(p.re//den,p.im//den)

def permanent_reference(a,inputs,q):
    from itertools import permutations
    cols=[j for j,n in enumerate(inputs) for _ in range(n)]
    rows=[i for i,n in enumerate(q) for _ in range(n)]
    if len(cols)!=len(rows) or len(cols)>8:raise ValueError("reference cap")
    p=sum((prod(a[r][cols[j]] for r,j in zip(rows,perm)) for perm in permutations(range(len(cols)))),GI(0))
    den=fprod(q)
    if p.re%den or p.im%den:raise ArithmeticError("nonintegral coefficient")
    return GI(p.re//den,p.im//den)

def cube_layers(d,extra=(0,),shuffle=None):
    """Actual multi-dimensional matchings, optionally additional complex layers."""
    m=1<<d;labels=tuple(range(m)) if shuffle is None else tuple(shuffle)
    if sorted(labels)!=list(range(m)):raise ValueError("bad labels")
    layers=[]
    for axis,g in [(i,H) for i in range(d)]+[(i,C) for i in extra]:
        layer=[]
        for j in range(m):
            if not j>>axis&1:
                b=j^(1<<axis);gate=g
                layer.append((labels[j],labels[b],gate))
        layers.append(tuple(layer))
    return tuple(layers)

def phase_twist(layers):
    """Break one orientation with same-norm -1 column phase, preserve gate resources."""
    out=list(layers);last=list(out[-1]);i,j,g=last[0]
    last[0]=(i,j,tuple((row[0],-1*row[1]) for row in g));out[-1]=tuple(last)
    return tuple(out)

class FilteredNetwork:
    """Fail-closed R6 frontier wrapper; exact zeros need no contraction."""
    def __init__(self,layers,inputs,group_cap=256):
        self.network=Network(layers,inputs)
        self.transfer,self.symmetries,self.info=discover(self.network,group_cap)
    def query(self,q,cap=100000):
        if len(q)!=self.network.m or any(type(x) is not int or x<0 for x in q):raise ValueError("invalid output")
        if sum(q)!=sum(self.network.inputs):return GI(0),dict(reason="photon_number")
        witness=suppressor(self.symmetries,q)
        if witness is not None:
            return GI(0),dict(reason="exact_symmetry",character=witness.character(q),input_permutation=witness.input_perm,output_permutation=witness.output_perm)
        c,stats=self.network.query(q,cap)
        return as_gi(c),dict(reason="frontier",**stats)
