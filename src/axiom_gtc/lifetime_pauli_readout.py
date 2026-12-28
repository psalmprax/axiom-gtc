"""R4-style lifetime scheduling for the exact frozen RY/CNOT readout.

Only the ideal classical numerical monomial execution changes. No HMR or
Toffoli operations exist in this trained circuit; no physical-QEC claim.
"""
from dataclasses import dataclass
from functools import lru_cache
import ctypes as C
from pathlib import Path
import numpy as np
from .frozen_pauli_readout import compile_readout

@lru_cache(maxsize=32)
def optimal_order(keys):
    """Minimum prefix nodes over all eight-coordinate permutations.

    At adding q after S, distinct projected monomials containing q on S|{q}
    exactly count nodes whose last variable is q. Subset DP explores every
    variable ordering implicitly. It does not optimize general arithmetic DAGs.
    """
    dp={0:(0,())}
    for mask in range(1,256):
        options=[]
        for q in range(8):
            b=1<<q
            if mask&b:
                prev=mask^b
                added=len({(x&mask,z&mask) for x,z in keys if (x|z)&b})
                options.append((dp[prev][0]+added,dp[prev][1]+(q,)))
        dp[mask]=min(options)
    return dp[255]

@dataclass(frozen=True)
class Plan:
    order:tuple
    operations:tuple # (source slot, destination slot, trig index, output index or -1)
    slots:int
    root_term:int
    terms:int


def make_plan(keys,order=None):
    keys=tuple(keys)
    if len(set(keys))!=len(keys) or not keys or any(type(x)!=int or type(z)!=int or x<0 or z<0 or (x|z)>255 or x&z for x,z in keys):raise ValueError('monomial domain')
    optimal_nodes,optimal=optimal_order(keys)
    order=optimal if order is None else tuple(order)
    if len(order)!=8 or set(order)!=set(range(8)):raise ValueError('coordinate order')
    children={0:{}};ends={};paths={0:()}
    for term,(x,z) in enumerate(keys):
        node=0
        for q in order:
            if not (x|z)&(1<<q):continue
            v=2*q+int(bool(z&(1<<q)))
            if v not in children[node]:
                nxt=len(children);children[node][v]=nxt;children[nxt]={};paths[nxt]=paths[node]+(v,)
            node=children[node][v]
        if node in ends:raise ValueError('duplicate leaf')
        ends[node]=term
    # For depth-first traversal each non-final child retains the parent; the
    # final child can overwrite it. Choose the most demanding child last.
    @lru_cache(None)
    def need(n):
        r=sorted((need(ch) for ch in children[n].values()),reverse=True)
        return 1 if not r else max(r[0],1+r[1] if len(r)>1 else 1)
    ops=[];peak=0;free=set();nextslot=0
    def allocate():
        nonlocal nextslot,peak
        if free:s=min(free);free.remove(s)
        else:s=nextslot;nextslot+=1;peak=max(peak,nextslot)
        return s
    def visit(n,slot):
        rows=sorted(children[n].items(),key=lambda x:(need(x[1]),x[0]))
        if not rows:
            if slot>=0:free.add(slot)
            return
        for j,(v,ch) in enumerate(rows):
            last=j==len(rows)-1
            dst=slot if last and slot>=0 else allocate()
            ops.append((slot,dst,v,ends.get(ch,-1)))
            visit(ch,dst)
    visit(0,-1)
    p=Plan(order,tuple(ops),peak,ends.get(0,-1),len(keys))
    if order==optimal and len(ops)!=optimal_nodes:raise AssertionError('DP witness disagreement')
    verify_plan(keys,p)
    return p


def verify_plan(keys,p):
    """Independently replay slot products as sets of exact symbolic factors."""
    expected=[frozenset(2*q+int(bool(z>>q&1)) for q in range(8) if (x|z)>>q&1) for x,z in keys]
    actual={};slots={};seen=set()
    if p.root_term>=0:actual[p.root_term]=frozenset()
    for src,dst,var,term in p.operations:
        if not 0<=dst<p.slots or not 0<=var<16 or (src!=-1 and src not in slots):raise ValueError('bad lifetime plan')
        factors=frozenset() if src==-1 else slots[src]
        if any(v//2==var//2 for v in factors):raise ValueError('repeated coordinate')
        prod=factors|{var};slots[dst]=prod;seen.add(dst)
        if term>=0:
            if term in actual or term>=len(expected):raise ValueError('invalid emission')
            actual[term]=prod
    if actual!={i:x for i,x in enumerate(expected)} or len(seen)!=p.slots:raise ValueError('monomial or slot mismatch')
    return True

class LifetimeFrozenReadout:
    def __init__(self,theta,projection=None,library=None,order=None):
        self.theta=np.ascontiguousarray(theta,dtype=np.float64)
        self.keys,self.coef,self.eliminated=compile_readout(self.theta)
        if projection is not None:
            p=np.asarray(projection,dtype=float)
            if p.ndim!=2 or p.shape[1]!=23 or not np.isfinite(p).all():raise ValueError('projection shape')
            self.coef=self.coef@p.T
        self.coef=np.ascontiguousarray(self.coef)
        self.plan=make_plan(self.keys,order);self.ops=np.ascontiguousarray(self.plan.operations,dtype=np.int16)
        self.fn=None
        if library is not None:
            self.lib=C.CDLL(str(Path(library).resolve()));self.fn=self.lib.lifetime_trie
            self.fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_void_p];self.fn.restype=C.c_int
    def __call__(self,x):
        x=np.ascontiguousarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or not np.isfinite(x).all():raise ValueError('invalid input')
        p=self.plan
        if self.fn is not None:
            v=np.empty((len(x),p.terms));ptr=lambda a:a.ctypes.data
            if self.fn(len(x),ptr(x),ptr(self.theta),len(p.operations),ptr(self.ops),p.slots,p.terms,p.root_term,ptr(v)):raise RuntimeError('invalid lifetime plan')
            return v@self.coef
        a=np.pi*x/2+self.theta[:8];f=np.stack((np.sin(a),np.cos(a)),axis=2).reshape(len(x),16).T
        slots=np.empty((p.slots,len(x)));v=np.empty((p.terms,len(x)))
        if p.root_term>=0:v[p.root_term]=1
        for src,dst,j,t in p.operations:
            if src==-1:slots[dst]=f[j]
            else:np.multiply(slots[src],f[j],out=slots[dst])
            if t>=0:v[t]=slots[dst]
        return v.T@self.coef

@dataclass(frozen=True)
class DAGPlan:
    # Operands 0..15 are resident input trig factors; >=16 are scratch slots.
    operations:tuple
    slots:int
    initial_terms:tuple
    root_term:int
    terms:int

@lru_cache(maxsize=32)
def make_dag_plan(keys, trials=160):
    """Bounded shared-factor search; exact symbolic DAG, not globally minimal.

    Search only factor topology (no learned coefficients or corpus samples).
    Greedy pair co-occurrence with deterministic diversified ties; for each
    DAG select a ready-node order favoring release of last-used products.
    Rank by multiplication count, then peak live scratch width.
    """
    import itertools,random
    from collections import Counter,defaultdict
    keys=tuple(keys);make_plan(keys) # validate exact support
    if type(trials)!=int or not 1<=trials<=1024:raise ValueError('search trials')
    original=[frozenset(2*q+int(bool(z>>q&1)) for q in range(8) if (x|z)>>q&1) for x,z in keys]
    best=None
    for trial in range(trials):
        rng=random.Random(920041+trial);terms=[set(x) for x in original];vals={i:frozenset((i,)) for i in range(16)};idx={v:i for i,v in vals.items()};ops={}
        while any(len(t)>1 for t in terms):
            c=Counter(tuple(sorted(x)) for t in terms for x in itertools.combinations(sorted(t),2));most=max(c.values());eligible=sorted(k for k,v in c.items() if v==most)
            if trial==0:a,b=max(eligible,key=lambda v:(len(vals[v[0]])+len(vals[v[1]]),-v[0],-v[1]))
            else:a,b=rng.choice(eligible)
            if vals[a]&vals[b]:raise AssertionError('overlapping factors')
            f=vals[a]|vals[b];new=idx.get(f)
            if new is None:new=len(vals);vals[new]=f;idx[f]=new;ops[new]=(a,b)
            for t in terms:
                if a in t and b in t:t.remove(a);t.remove(b);t.add(new)
        terminals={next(iter(v)):i for i,v in enumerate(terms) if v};root=next((i for i,v in enumerate(terms) if not v),-1)
        if len(ops)>0 and best is not None and len(ops)>len(best.operations):continue
        children=defaultdict(list);left=Counter();ready=[]
        for k,parents in ops.items():
            for a in parents:children[a].append(k);left[a]+=1
        completed=set(range(16));remaining=set(ops);slots={};free=set();peak=0;plan=[]
        while remaining:
            ready=[k for k in remaining if set(ops[k])<=completed]
            if not ready:raise AssertionError('cycle')
            def priority(k):
                a,b=ops[k];ret=sum(p>=16 and left[p]==1 for p in (a,b));return (ret,int(left[k]==0),-left[k],-k)
            k=max(ready,key=priority);a,b=ops[k];src=[v if v<16 else 16+slots[v] for v in (a,b)]
            for v in (a,b):
                left[v]-=1
                if v>=16 and left[v]==0:free.add(slots.pop(v))
            if free:dst=min(free);free.remove(dst)
            else:dst=peak;peak+=1
            plan.append((*src,dst,terminals.get(k,-1)))
            if left[k]:slots[k]=dst
            else:free.add(dst)
            remaining.remove(k);completed.add(k)
        p=DAGPlan(tuple(plan),peak,tuple(terminals.get(i,-1) for i in range(16)),root,len(keys))
        verify_dag_plan(keys,p)
        if best is None or (len(p.operations),p.slots,p.operations)<(len(best.operations),best.slots,best.operations):best=p
    return best


def verify_dag_plan(keys,p):
    expected=[frozenset(2*q+int(bool(z>>q&1)) for q in range(8) if (x|z)>>q&1) for x,z in keys]
    if len(p.initial_terms)!=16 or p.terms!=len(keys):raise ValueError('bad DAG plan')
    actual={};slots={};seen=set()
    def emit(t,v):
        if t>=0:
            if t in actual or t>=p.terms:raise ValueError('duplicate/invalid term')
            actual[t]=v
        elif t!=-1:raise ValueError('malformed term')
    emit(p.root_term,frozenset())
    for i,t in enumerate(p.initial_terms):emit(t,frozenset((i,)))
    def read(v):
        if 0<=v<16:return frozenset((v,))
        if v<16 or v-16 not in slots:raise ValueError('invalid slot read')
        return slots[v-16]
    for a,b,d,t in p.operations:
        x,y=read(a),read(b)
        if any(u//2==v//2 for u in x for v in y) or not 0<=d<p.slots:raise ValueError('invalid factors/slot')
        z=x|y;slots[d]=z;seen.add(d);emit(t,z)
    if actual!={i:x for i,x in enumerate(expected)} or len(seen)!=p.slots:raise ValueError('DAG monomial mismatch')
    return True


class DAGFrozenReadout(LifetimeFrozenReadout):
    def __init__(self,theta,projection=None,library=None,trials=160):
        super().__init__(theta,projection,None);self.plan=make_dag_plan(tuple(self.keys),trials);self.ops=np.ascontiguousarray(self.plan.operations,dtype=np.int16);self.initial=np.array(self.plan.initial_terms,dtype=np.int16)
        if library is not None:
            self.lib=C.CDLL(str(Path(library).resolve()));self.fn=self.lib.dag_lifetime
            self.fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_void_p,C.c_void_p];self.fn.restype=C.c_int
    def __call__(self,x):
        x=np.ascontiguousarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or not np.isfinite(x).all():raise ValueError('invalid input')
        p=self.plan
        if self.fn is not None:
            v=np.empty((len(x),p.terms));ptr=lambda a:a.ctypes.data
            if self.fn(len(x),ptr(x),ptr(self.theta),len(p.operations),ptr(self.ops),p.slots,p.terms,p.root_term,ptr(self.initial),ptr(v)):raise RuntimeError('invalid DAG plan')
            return v@self.coef
        a=np.pi*x/2+self.theta[:8];f=np.stack((np.sin(a),np.cos(a)),axis=2).reshape(len(x),16).T
        slots=np.empty((p.slots,len(x)));v=np.empty((p.terms,len(x)))
        if p.root_term>=0:v[p.root_term]=1
        for i,t in enumerate(p.initial_terms):
            if t>=0:v[t]=f[i]
        for a,b,d,t in p.operations:
            np.multiply(f[a] if a<16 else slots[a-16],f[b] if b<16 else slots[b-16],out=slots[d])
            if t>=0:v[t]=slots[d]
        return v.T@self.coef


def dag_digest(p):
    import hashlib,json
    return hashlib.sha256(json.dumps((p.operations,p.slots,p.initial_terms,p.root_term,p.terms),separators=(',',':')).encode()).hexdigest()

def unrolled_source(keys,p):
    """Generate C only from an independently checked static numeric DAG."""
    verify_dag_plan(keys,p)
    code=['#include <math.h>','#include <stddef.h>',f'const char* frozen_r4_plan_digest(void){{return "{dag_digest(p)}";}}',
          'int frozen_r4_dag(size_t rows,const double* restrict x,const double* restrict theta,double* restrict out){',
          'if(!rows||rows>1024)return 1;',f'for(size_t r=0;r<rows;r++){{double* restrict dst=out+r*{p.terms};']
    for q in range(8):code.append(f'double a{q}=1.57079632679489661923*x[r*8+{q}]+theta[{q}];double f{2*q}=sin(a{q}),f{2*q+1}=cos(a{q});')
    if p.slots:code.append('double '+','.join('s'+str(j) for j in range(p.slots))+';')
    if p.root_term>=0:code.append(f'dst[{p.root_term}]=1.;')
    for i,t in enumerate(p.initial_terms):
        if t>=0:code.append(f'dst[{t}]=f{i};')
    def ref(v):return f'f{v}' if v<16 else f's{v-16}'
    for a,b,d,t in p.operations:
        code.append(f's{d}={ref(a)}*{ref(b)};')
        if t>=0:code.append(f'dst[{t}]=s{d};')
    return '\n'.join(code+['}return 0;}',''])

class UnrolledDAGFrozenReadout(DAGFrozenReadout):
    def __init__(self,theta,projection,library):
        super().__init__(theta,projection,None);self.lib=C.CDLL(str(Path(library).resolve()));digest=self.lib.frozen_r4_plan_digest;digest.restype=C.c_char_p
        if digest().decode()!=dag_digest(self.plan):raise ValueError('incompatible static DAG ABI')
        self.fn=self.lib.frozen_r4_dag;self.fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p];self.fn.restype=C.c_int
    def __call__(self,x):
        x=np.ascontiguousarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or not np.isfinite(x).all():raise ValueError('invalid input')
        v=np.empty((len(x),self.plan.terms));ptr=lambda a:a.ctypes.data
        if self.fn(len(x),ptr(x),ptr(self.theta),ptr(v)):raise RuntimeError('invalid static DAG')
        return v@self.coef
