"""Exact cyclotomic optical constants and monomial symmetry, order 20."""
from dataclasses import dataclass
from functools import lru_cache
from collections import deque
from itertools import permutations
from math import prod,factorial
from prime_photon import cyclotomic,reduce_root

ORDER=20; DEG=len(cyclotomic(ORDER))-1
ZERO=(0,)*DEG;ONE=(1,)+(0,)*(DEG-1)
def integer(x):return (x,)+(0,)*(DEG-1)
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def neg(a):return tuple(-x for x in a)
@lru_cache(maxsize=65536)
def mul(a,b):
    if not any(a) or not any(b):return ZERO
    if a==ONE:return b
    if b==ONE:return a
    c=[0]*(2*DEG-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y:c[i+j]+=x*y
    return reduce_root(c,ORDER)
@lru_cache(maxsize=20)
def root(k):
    c=[0]*ORDER;c[k%ORDER]=1;return reduce_root(c,ORDER)
def scale(a,n):return tuple(n*x for x in a)
def conj(a):
    s=ZERO
    for i,x in enumerate(a):
        if x:s=add(s,scale(root((-i)%ORDER),x))
    return s
def power(a,n):
    if n<0:raise ValueError("nonnegative exponent")
    s=ONE
    while n:
        if n&1:s=mul(s,a)
        a=mul(a,a);n//=2
    return s
def total(seq):
    s=ZERO
    for a in seq:s=add(s,a)
    return s
PHI=add(ONE,add(root(4),root(16)))
SQRT5=add(scale(PHI,2),integer(-1))
H=((ONE,ONE),(ONE,integer(-1)))
G=((PHI,ONE),(ONE,neg(PHI)))
R=((integer(2),ONE),(ONE,integer(-2)))
# Same normalization for F5 and Householder perturbation: both squared norm 25.
F5=tuple(tuple(mul(SQRT5,root((4*i*j)%ORDER)) for j in range(5)) for i in range(5))
Q5=tuple(tuple(integer(3 if i==j else -2) for j in range(5)) for i in range(5))

def gate_norm(g):
    m=len(g);assert m and all(len(row)==m for row in g)
    norm=total(mul(conj(row[0]),row[0]) for row in g)
    if norm==ZERO:raise ValueError("zero norm")
    for j in range(m):
        for k in range(m):
            if total(mul(conj(row[j]),row[k]) for row in g)!=(norm if j==k else ZERO):raise ValueError("not scaled unitary")
    return norm

def layers_for(d,mixer='golden',perturbed=False,labels=None):
    """5 × 2^d connected mode geometry, exact fifth-root and mixing layers."""
    m=5*(1<<d);labels=tuple(range(m)) if labels is None else tuple(labels)
    if sorted(labels)!=list(range(m)):raise ValueError("bad labels")
    index=lambda x,y:labels[x+5*y]
    layers=[]
    layers.append(tuple((tuple(index(x,y) for x in range(5)),Q5 if perturbed and y==0 else F5) for y in range(1<<d)))
    for bit in range(d):
        layers.append(tuple(((index(x,y),index(x,y^(1<<bit))),H) for x in range(5) for y in range(1<<d) if not y>>bit&1))
    if mixer!='none':
        gate=G if mixer=='golden' else R if mixer=='rational' else None
        if gate is None:raise ValueError("unknown mixer")
        layers.append(tuple(((index(x,y),index(x,y^1)),gate) for x in range(5) for y in range(1<<d) if not y&1))
    return tuple(layers)

def transfer(layers,m):
    a=tuple(tuple(ONE if i==j else ZERO for j in range(m)) for i in range(m));norm=ONE
    for layer in layers:
        if sorted(w for wires,_ in layer for w in wires)!=list(range(m)):raise ValueError("incomplete layer")
        norms={gate_norm(g) for _,g in layer}
        if len(norms)!=1:raise ValueError("different norms within layer")
        norm=mul(norm,norms.pop());b=[None]*m
        for wires,g in layer:
            for i,r in enumerate(wires):b[r]=tuple(total(mul(v,a[s][j]) for v,s in zip(g[i],wires)) for j in range(m))
        a=tuple(b)
    return a,norm

def compose(p,q):return tuple(p[q[i]] for i in range(len(p)))
def candidate_group(layers,m,cap=256):
    ident=tuple(range(m));gens=[]
    for layer in layers:
        p=list(ident)
        for wires,_ in layer:
            for i,w in enumerate(wires):p[w]=wires[(i+1)%len(wires)]
        gens.append(tuple(p))
    seen={ident};out=[ident];todo=deque(out)
    while todo:
        p=todo.popleft()
        for g in gens:
            q=compose(g,p)
            if q in seen:continue
            if len(seen)>=cap:return out,True
            seen.add(q);out.append(q);todo.append(q)
    return out,False
@dataclass(frozen=True)
class Sym:
    pin:tuple
    pout:tuple
    phases:tuple
    def transform(self,q):
        r=[0]*len(q)
        for j,k in enumerate(self.pout):r[k]=q[j]
        return tuple(r)
    def character(self,q):return sum(x*y for x,y in zip(q,self.phases))%ORDER
    def suppresses(self,q):return self.transform(q)==tuple(q) and self.character(q)!=0

def discover(a,layers,inputs,phase_exponents=tuple(range(20)),cap=256):
    m=len(inputs);cand,truncated=candidate_group(layers,m,cap)
    lookup={}
    for s,row in enumerate(a):
        for e in phase_exponents:
            key=tuple(mul(root(e),x) for x in row)
            if key in lookup:raise ValueError("noninjective phase row lookup")
            lookup[key]=(s,e)
    admitted=[];invariant=0;rejected=0
    for p in cand:
        if any(inputs[j]!=inputs[p[j]] for j in range(m)):continue
        invariant+=1
        rows=[lookup.get(tuple(row[j] for j in p)) for row in a]
        if any(x is None for x in rows) or len({x[0] for x in rows})!=m:rejected+=1;continue
        if p==tuple(range(m)):continue
        out=[0]*m;phase=[0]*m
        for r,(s,e) in enumerate(rows):out[s]=r;phase[s]=e
        admitted.append(Sym(p,tuple(out),tuple(phase)))
    return tuple(admitted),dict(candidates=len(cand),invariant=invariant,rejected=rejected,admitted=len(admitted),truncated=truncated)
def coefficient(a,inp,q):
    cs=[j for j,n in enumerate(inp) for _ in range(n)];rs=[i for i,n in enumerate(q) for _ in range(n)]
    if len(cs)!=len(rs) or len(cs)>12:raise ValueError("photon count/DP cap")
    state={0:ONE}
    for r in rs:
        nxt={}
        for mask,c in state.items():
            for j,s in enumerate(cs):
                if mask>>j&1:continue
                k=mask|(1<<j);nxt[k]=add(nxt.get(k,ZERO),mul(c,a[r][s]))
        state={k:v for k,v in nxt.items() if any(v)}
    p=state.get((1<<len(cs))-1,ZERO);den=prod(factorial(x) for x in q)
    if any(v%den for v in p):raise ArithmeticError("noninteger coefficient")
    return tuple(v//den for v in p)
def reference(a,inp,q):
    cs=[j for j,n in enumerate(inp) for _ in range(n)];rs=[i for i,n in enumerate(q) for _ in range(n)]
    if len(cs)!=len(rs) or len(cs)>7:raise ValueError("reference cap")
    def term(p):
        r=ONE
        for x,j in zip(rs,p):r=mul(r,a[x][cs[j]])
        return r
    p=total(term(s) for s in permutations(range(len(cs))));den=prod(factorial(x) for x in q)
    assert not any(v%den for v in p)
    return tuple(v//den for v in p)
def compositions(k,m):
    if m==1:yield (k,);return
    for x in range(k+1):
        for y in compositions(k-x,m-1):yield (x,)+y
def filtered(a,inp,q,ss):return ZERO if any(s.suppresses(q) for s in ss) else coefficient(a,inp,q)
