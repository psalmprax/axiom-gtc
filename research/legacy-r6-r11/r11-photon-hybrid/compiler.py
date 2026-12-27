"""Automatic exact optical query portfolio. No approximate-success fallback."""
from math import prod,factorial
from collections import defaultdict
from functools import lru_cache
import frontier as gf
import symmetry as gs
import constants as cf
import prime_photon as pf

def components(layers,m,domain):
    # Safe structural components: no gate couples modes in different sets.
    p=list(range(m))
    def find(x):
        while p[x]!=x:p[x]=p[p[x]];x=p[x]
        return x
    for layer in layers:
        for gate in layer:
            wires=gate[:2] if domain=='gaussian' else gate[0]
            a=find(wires[0])
            for w in wires[1:]:p[find(w)]=a
    out=defaultdict(list)
    for i in range(m):out[find(i)].append(i)
    return tuple(tuple(v) for v in out.values())

def local_layers(layers,wires,domain):
    mapping={w:i for i,w in enumerate(wires)}
    if domain=='gaussian':return tuple(tuple((mapping[a],mapping[b],g) for a,b,g in layer if a in mapping) for layer in layers)
    return tuple(tuple((tuple(mapping[w] for w in ws),g) for ws,g in layer if ws[0] in mapping) for layer in layers)

def invariant_candidate(layers,inp,domain):
    candidates,_=(gs if domain=='gaussian' else cf).candidate_group(layers,len(inp))
    ident=tuple(range(len(inp)))
    return any(p!=ident and all(inp[j]==inp[p[j]] for j in range(len(inp))) for p in candidates)

def select(domain,layers,inputs,requests):
    """Fixed pre-benchmark heuristic, deliberately simple and auditable."""
    k=sum(inputs);m=len(inputs)
    if domain=='gaussian':
        sym=requests>=96 and 3<=k<=8 and m<=32 and invariant_candidate(layers,inputs,domain)
        # Sparse permanent is predictable for small photon count; frontier for
        # high photon count instead of exponentially many labelled subsets.
        base='permanent' if k<=7 else 'frontier'
        return ('sym-'+base) if sym else base
    if domain=='cyclotomic':
        return 'sym-permanent' if requests>=64 and k>=3 and invariant_candidate(layers,inputs,domain) else 'permanent'
    raise ValueError(domain)

class LocalPlan:
    def __init__(self,layers,inputs,domain,requests,route=None):
        self.layers=layers;self.inputs=inputs;self.domain=domain;self.route=route or select(domain,layers,inputs,requests);self.allow_fallback=route is None;self.fallbacks=0
        self.sym=();self.net=None;self.a=None
        if domain=='gaussian':
            self.net=gf.Network(layers,inputs);self.denominator=self.net.denominator
            if self.route.startswith('sym-'):
                self.a,self.sym,self.info=gs.discover(self.net)
            elif self.route=='permanent':self.a=gs.transfer(layers,len(inputs))
        elif domain=='cyclotomic':
            self.a,scale=cf.transfer(layers,len(inputs))
            self.denominator=cf.scale(cf.power(scale,sum(inputs)),prod(factorial(x) for x in inputs))
            if self.route.startswith('sym-'):self.sym,self.info=cf.discover(self.a,layers,inputs)
        else:raise ValueError(domain)
        self.cache={};self.hits=0;self.suppressed=0
    def coefficient(self,q,cap=100000):
        if q in self.cache:self.hits+=1;return self.cache[q]
        if sum(q)!=sum(self.inputs):v=gf.GI(0) if self.domain=='gaussian' else cf.ZERO
        elif any(s.suppresses(q) for s in self.sym):
            v=gf.GI(0) if self.domain=='gaussian' else cf.ZERO;self.suppressed+=1
        elif self.domain=='gaussian':
            if self.route.endswith('frontier'):
                try:v=gf.as_gi(self.net.query(q,cap)[0])
                except gf.CapExceeded:
                    if not self.allow_fallback or sum(self.inputs)>14:raise
                    if self.a is None:self.a=gs.transfer(self.layers,len(self.inputs))
                    self.fallbacks+=1;v=gs.permanent_dp(self.a,self.inputs,q)
            else:v=gs.permanent_dp(self.a,self.inputs,q)
        else:v=cf.coefficient(self.a,self.inputs,q)
        # Bounded deterministic cache; all exact computed values remain valid.
        if len(self.cache)<8192:self.cache[q]=v
        return v

class LayeredPlan:
    def __init__(self,domain,layers,inputs,requests,forced=None):
        if len(inputs)<2 or any(type(x) is not int or x<0 for x in inputs):raise ValueError("invalid input")
        if type(requests) is not int or requests<1:raise ValueError("query estimate required")
        self.domain=domain;self.inputs=tuple(inputs);self.layers=tuple(layers)
        groups=components(layers,len(inputs),domain) if forced in (None,'factor') else (tuple(range(len(inputs))),)
        self.blocks=[];self.plans={}
        for wires in groups:
            ll=local_layers(layers,wires,domain);inp=tuple(inputs[w] for w in wires)
            key=ll,inp
            if key not in self.plans:
                route=None if forced in (None,'factor') else forced
                self.plans[key]=LocalPlan(ll,inp,domain,requests,route)
            self.blocks.append((wires,self.plans[key]))
        self.route='factor' if len(groups)>1 else self.blocks[0][1].route
        if domain=='gaussian':self.denominator=prod(p.denominator for _,p in self.blocks)
        else:
            self.denominator=cf.ONE
            for _,p in self.blocks:self.denominator=cf.mul(self.denominator,p.denominator)
    def coefficient(self,q,cap=100000):
        q=tuple(q)
        if len(q)!=len(self.inputs) or any(type(x) is not int or x<0 for x in q):raise ValueError("invalid output")
        if sum(q)!=sum(self.inputs):return gf.GI(0) if self.domain=='gaussian' else cf.ZERO
        v=gf.GI(1) if self.domain=='gaussian' else cf.ONE
        for wires,p in self.blocks:
            x=p.coefficient(tuple(q[w] for w in wires),cap)
            if self.domain=='gaussian':
                v=v*x
                if not v:break
            else:
                v=cf.mul(v,x)
                if v==cf.ZERO:break
        return v
    def stats(self):return dict(route=self.route,blocks=len(self.blocks),unique_local_plans=len(self.plans),local_routes=[p.route for p in self.plans.values()],cache_hits=sum(p.hits for p in self.plans.values()),symmetry_zeros=sum(p.suppressed for p in self.plans.values()),exact_fallbacks=sum(p.fallbacks for p in self.plans.values()))

def crt_pair(n):
    f=pf.factorization(n)
    if len(f)<2:return None
    a=f[0][0]**f[0][1];return a,n//a

class FourierPlan:
    def __init__(self,inputs,requests,forced=None):
        self.f=pf.Fourier(inputs);self.inputs=tuple(inputs);self.n=len(inputs);self.route=forced or ('fourier-crt' if self.f.order>1 and crt_pair(self.n) and requests>=32 else 'fourier-sym' if self.f.order>1 else 'fourier-raw')
        self.pair=crt_pair(self.n) if self.route=='fourier-crt' else None
        self.table=None
        if self.pair:
            a,b=self.pair;self.table=tuple(tuple(pf.crt_exponent(i,j,a,b) for j in range(self.n)) for i in range(self.n))
            assert all(self.table[i][j]==i*j%self.n for i in range(self.n) for j in range(self.n))
        self.denominator=self.n**sum(inputs)*prod(factorial(x) for x in inputs)
        self.cache={};self.hits=0;self.suppressed=0
    def dp_table(self,outs):
        n=self.n;ins=self.f.ins;k=len(ins)
        if k>16:raise ValueError("subset capacity cap")
        states={0:[1]+[0]*(n-1)}
        for row in outs:
            nxt={}
            for mask,a in states.items():
                for j,col in enumerate(ins):
                    if mask>>j&1:continue
                    dst=nxt.setdefault(mask|(1<<j),[0]*n);shift=self.table[row][col]
                    for e,v in enumerate(a):
                        if v:dst[(e+shift)%n]+=v
            states=nxt
        return pf.reduce_root(states[(1<<k)-1],n)
    def coefficient(self,q,cap=100000):
        q=tuple(q)
        if len(q)!=self.n or any(type(x) is not int or x<0 for x in q):raise ValueError("invalid output")
        if sum(q)!=sum(self.inputs):return self.f.zero
        if q in self.cache:self.hits+=1;return self.cache[q]
        if self.route!='fourier-raw' and self.f.suppressed(q):v=self.f.zero;self.suppressed+=1
        elif self.table is not None:v=self.dp_table(pf.occupations(q))
        else:v=self.f.coefficient(q,False)
        # R8 returns permanent numerator; normalize to common unnormalized
        # creation-polynomial coefficient by dividing repeated output slots.
        den=prod(factorial(x) for x in q)
        if any(c%den for c in v):raise ArithmeticError("noninteger coefficient")
        v=tuple(c//den for c in v)
        if len(self.cache)<8192:self.cache[q]=v
        return v
    def stats(self):return dict(route=self.route,crt_pair=self.pair,cache_hits=self.hits,symmetry_zeros=self.suppressed)
def compile_plan(spec,requests,forced=None):
    domain=spec['domain']
    if domain=='fourier':return FourierPlan(spec['inputs'],requests,forced)
    return LayeredPlan(domain,spec['layers'],spec['inputs'],requests,forced)
