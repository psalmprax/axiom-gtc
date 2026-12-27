"""Exact bounded occupation-factor elimination on layered passive networks."""
from dataclasses import dataclass
from math import comb, factorial, prod
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from heapq import heappush, heappop

@dataclass(frozen=True)
class GI:
    """Gaussian integer, with exact arbitrary precision components."""
    re:int
    im:int=0
    def __bool__(self): return self.re!=0 or self.im!=0
    def __add__(self, x):
        x=as_gi(x); return GI(self.re+x.re,self.im+x.im)
    __radd__=__add__
    def __mul__(self,x):
        x=as_gi(x); return GI(self.re*x.re-self.im*x.im,self.re*x.im+self.im*x.re)
    __rmul__=__mul__
    def __pow__(self,n):
        if n<0: raise ValueError("negative exponent")
        result=GI(1); x=self
        while n:
            if n&1: result=result*x
            x=x*x; n//=2
        return result
    def conj(self): return GI(self.re,-self.im)
    def norm2(self): return self.re*self.re+self.im*self.im

def as_gi(x):
    if isinstance(x,GI): return x
    if type(x) is int:return GI(x)
    raise ValueError("only real or Gaussian integers")

def norm2(x): return x*x if type(x) is int else x.norm2()
def conjugate(x): return x if type(x) is int else x.conj()
def fprod(q):return prod(factorial(x) for x in q)
def gate_norm(g):
    if len(g)!=2 or any(len(row)!=2 for row in g):raise ValueError("2x2 gates required")
    x,y,z,w=g[0][0],g[0][1],g[1][0],g[1][1]
    for v in (x,y,z,w):as_gi(v)
    n=norm2(x)+norm2(z)
    if n==0 or norm2(y)+norm2(w)!=n or conjugate(x)*y+conjugate(z)*w:
        raise ValueError("columns must be exactly orthogonal and equal-norm")
    return n

H=((1,1),(1,-1))
I=GI(0,1)
C=((1,I),(I,1))

@lru_cache(maxsize=16384)
def amp(g,a,b,x):
    if not 0<=x<=a+b:return 0
    return sum(comb(a,k)*comb(b,x-k)*g[0][0]**k*g[1][0]**(a-k)*
               g[0][1]**(x-k)*g[1][1]**(b-x+k) for k in range(max(0,x-b),min(a,x)+1))

@dataclass
class Factor:
    variables:tuple
    values:dict

class CapExceeded(RuntimeError):pass

def join(a,b,cap,stats):
    av,bv=a.variables,b.variables
    common=tuple(x for x in av if x in bv)
    ia=[av.index(x) for x in common]; ib=[bv.index(x) for x in common]
    rest=[j for j,x in enumerate(bv) if x not in av]
    lookup=defaultdict(list)
    for k,v in b.values.items():
        lookup[tuple(k[j] for j in ib)].append((tuple(k[j] for j in rest),v))
    result={}
    for k,c in a.values.items():
        for tail,d in lookup.get(tuple(k[j] for j in ia),()):
            stats["join_products"]+=1
            if stats["join_products"]>cap*100:raise CapExceeded("arithmetic work cap")
            e=c*d
            if e:result[k+tail]=e
            if len(result)>cap:raise CapExceeded("factor row cap")
    stats["peak_rows"]=max(stats["peak_rows"],len(result))
    return Factor(av+tuple(bv[j] for j in rest),result)

def reduce_var(f,x):
    i=f.variables.index(x); d=defaultdict(int)
    for k,v in f.values.items():d[k[:i]+k[i+1:]]+=v
    return Factor(f.variables[:i]+f.variables[i+1:],{k:v for k,v in d.items() if v})

def ring_layers(m,depth,complex_gates=False):
    if m<4 or m%2 or depth<1:raise ValueError("even m>=4, positive depth")
    return tuple(tuple((i,(i+1)%m,C if complex_gates and t%2 else H)
        for i in range(t%2,m,2)) for t in range(depth))

class Network:
    def __init__(self,layers,inputs):
        self.layers=tuple(tuple((i,j,tuple(map(tuple,g))) for i,j,g in layer) for layer in layers)
        self.inputs=tuple(inputs);self.m=len(inputs);self.depth=len(layers)
        if not self.depth or not self.m or any(type(x) is not int or x<0 for x in inputs):raise ValueError("invalid input")
        scales=[]
        for layer in self.layers:
            if sorted(x for i,j,_ in layer for x in (i,j))!=list(range(self.m)):raise ValueError("layers need exact disjoint mode coverage")
            norms={gate_norm(g) for _,_,g in layer}
            if len(norms)!=1:raise ValueError("common layer norm required")
            scales.append(norms.pop())
        self.denominator=fprod(inputs)*prod(scales)**sum(inputs)
        self.past=[tuple({i} for i in range(self.m))]
        for layer in self.layers:
            old=self.past[-1];new=[None]*self.m
            for i,j,_ in layer:new[i]=new[j]=old[i]|old[j]
            self.past.append(tuple(new))
        self.future=[None]*(self.depth+1);self.future[-1]=tuple({i} for i in range(self.m))
        for t in reversed(range(self.depth)):
            old=self.future[t+1];new=[None]*self.m
            for i,j,_ in self.layers[t]:new[i]=new[j]=old[i]|old[j]
            self.future[t]=tuple(new)

    def query(self,outputs,cap=100000):
        q=tuple(outputs)
        if len(q)!=self.m or any(type(x) is not int or x<0 for x in q):raise ValueError("invalid output")
        stats={"peak_rows":0,"join_products":0,"eliminations":0,"max_frontier_variables":0,"gate_trials":0}
        if sum(q)!=sum(self.inputs):return 0,stats
        d=self.depth
        limits={(t,i):min(sum(self.inputs[j] for j in self.past[t][i]),sum(q[j] for j in self.future[t][i]))
                for t in range(1,d) for i in range(self.m)}
        factors=[]
        for t,layer in enumerate(self.layers):
            for i,j,g in layer:
                keys=((t,i),(t,j),(t+1,i),(t+1,j))
                free=tuple(k for k in keys if k[0] not in (0,d))
                ranges=[(self.inputs[k[1]],) if k[0]==0 else (q[k[1]],) if k[0]==d else range(limits[k]+1) for k in keys]
                values={}
                for a in ranges[0]:
                    for b in ranges[1]:
                        for x in ranges[2]:
                            stats["gate_trials"]+=1
                            if stats["gate_trials"]>cap*100:raise CapExceeded("gate work cap")
                            y=a+b-x
                            if y not in ranges[3]:continue
                            c=amp(g,a,b,x)
                            if c: values[tuple(v for k,v in zip(keys,(a,b,x,y)) if k in free)]=c
                            if len(values)>cap:raise CapExceeded("gate factor row cap")
                if not values:return 0,stats
                stats["peak_rows"]=max(stats["peak_rows"],len(values))
                factors.append(Factor(free,values))
        # Maintain incidence lists and update only neighbors of eliminated variables.
        # This is the same deterministic minimum frontier heuristic without global rescans.
        active={j:f for j,f in enumerate(factors)}
        incidence={v:set() for v in limits}
        for j,f in active.items():
            for v in f.variables:incidence[v].add(j)
        remaining=set(limits);version={v:0 for v in remaining};heap=[]
        def update(v):
            union=set(k for j in incidence[v] for k in active[j].variables)
            version[v]+=1
            heappush(heap,(prod(limits[k]+1 for k in union-{v}),len(union),v,version[v]))
        for v in remaining:update(v)
        next_id=len(active)
        while remaining:
            _,_,x,rev=heappop(heap)
            if x not in remaining or rev!=version[x]:continue
            remaining.remove(x)
            ids=sorted(incidence[x])
            fs=[active[j] for j in ids]
            if not fs:continue
            touched=set(k for f in fs for k in f.variables)-{x}
            for j in ids:
                f=active.pop(j)
                for k in f.variables:incidence[k].remove(j)
            fs.sort(key=lambda f:len(f.values));f=fs.pop(0)
            for other in fs:f=join(f,other,cap,stats)
            stats["eliminations"]+=1;stats["max_frontier_variables"]=max(stats["max_frontier_variables"],len(f.variables))
            f=reduce_var(f,x)
            if not f.values:return 0,stats
            active[next_id]=f
            for v in f.variables:incidence[v].add(next_id)
            next_id+=1
            for v in touched: update(v)
        return prod(f.values[()] for f in active.values()),stats

    def probability(self,q,cap=100000):
        c,_=self.query(q,cap)
        return Fraction(norm2(c)*fprod(q),self.denominator)

    def propagate(self,cap=1000000):
        """Independent full-state reference, no query, sequential gate polynomial substitution."""
        state={self.inputs:1};peak=1
        for layer in self.layers:
            for i,j,g in layer:
                nxt=defaultdict(int)
                for q,v in state.items():
                    # Independent repeated linear multiplication, not binomial gate kernel.
                    poly={0:1}
                    for col,n in ((0,q[i]),(1,q[j])):
                        for _ in range(n):
                            new=defaultdict(int)
                            for k,c in poly.items():
                                new[k+1]+=c*g[0][col];new[k]+=c*g[1][col]
                            poly={k:c for k,c in new.items() if c}
                    for x,c in poly.items():
                        p=list(q);p[i]=x;p[j]=q[i]+q[j]-x
                        nxt[tuple(p)]+=v*c
                        if len(nxt)>cap:raise CapExceeded("full sparse row cap")
                state={k:v for k,v in nxt.items() if v};peak=max(peak,len(state))
        return state,peak
