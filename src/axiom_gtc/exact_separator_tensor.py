"""Exact query-aware separator contraction of local Boolean gate tensors.

The network is derived directly from unitary matrix entries. Binary wire
variables are shared across diagonal gates, H produces one path variable,
and reversible classical gates impose exact local truth-table constraints.
No global wavefunction, phase-polynomial expansion, approximate truncation
or unverified rank assumption. Basis queries restrict output bits; Pauli
and marginal queries contract a conjugate replica joined at output bits.
"""
from collections import OrderedDict,defaultdict
from dataclasses import dataclass
from hashlib import sha256
from random import Random
import json
from .exact_frame_simulator import (
    Cyclo,CZERO,CONE,ExactFrameSimulator,GATE_ARITY,
    _ZERO,_ONE,_add,_neg,_mul,_conj,_iphase,
)

_MINUS_ONE=(-1,0,0,0)
_ROOTS=((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),
        (-1,0,0,0),(0,-1,0,0),(0,0,-1,0),(0,0,0,-1))


class SeparatorLimit(ValueError):
    """Explicit exact contraction resource refusal."""


def _product(a,b):
    if a==_ZERO or b==_ZERO:return _ZERO
    if a==_ONE:return b
    if b==_ONE:return a
    if a==_MINUS_ONE:return _neg(b)
    if b==_MINUS_ONE:return _neg(a)
    return _mul(a,b)


@dataclass(frozen=True)
class Factor:
    scope: tuple
    values: tuple


def _truth(lits,function):
    # Literal (variable, complement); -1 denotes a known Boolean constant.
    scope=tuple(sorted({q for q,_ in lits if q>=0}))
    pos={q:i for i,q in enumerate(scope)}
    values=tuple(function(*(f if q<0 else ((a>>pos[q])&1)^f for q,f in lits))
                 for a in range(1<<len(scope)))
    return Factor(scope,values)


def _restrict(factor,fixed):
    if not any(q in fixed for q in factor.scope):return factor
    scope=tuple(q for q in factor.scope if q not in fixed)
    pos={q:i for i,q in enumerate(scope)}
    values=[]
    for a in range(1<<len(scope)):
        old=sum((fixed[q] if q in fixed else (a>>pos[q])&1)<<i for i,q in enumerate(factor.scope))
        values.append(factor.values[old])
    return Factor(scope,tuple(values))


def _replica(factor,mapping):
    lits=[mapping[q] for q in factor.scope]
    return _truth(lits,lambda *b:_conj(factor.values[sum(v<<i for i,v in enumerate(b))]))


def _project(word,positions):
    return sum(((word>>q)&1)<<i for i,q in enumerate(positions))


@dataclass(frozen=True)
class _Plan:
    operations: tuple
    residual: tuple
    metrics: dict
    certificate: dict


def _build_plan(scopes,max_table,max_live,max_work):
    active={i:s for i,s in enumerate(scopes)}
    by_var=defaultdict(set);adj=defaultdict(set)
    for i,scope in active.items():
        for q in scope:
            by_var[q].add(i);adj[q].update(x for x in scope if x!=q)
    live=sum(1<<len(s) for s in scopes);peak_live=live
    if live>max_live:raise SeparatorLimit('initial tensor entries exceed live cap')
    peak=max((1<<len(s) for s in scopes),default=1);work=0;ops=[];order=[]
    next_id=len(active)
    while adj:
        min_degree=min(map(len,adj.values()))
        candidates=[q for q in adj if len(adj[q])==min_degree]
        # Degree predicts table width; fill breaks ties using only graph.
        def score(q):
            a=sorted(adj[q]);return (sum(v not in adj[u] for i,u in enumerate(a) for v in a[i+1:]),q)
        q=min(candidates,key=score);ids=tuple(sorted(by_var[q]))
        union=tuple(sorted(set().union(*(active[i] for i in ids))))
        if set(union)!={q}|adj[q]:raise AssertionError('separator graph consistency')
        out=tuple(v for v in union if v!=q);entries=1<<len(union)
        work+=entries*len(ids)
        if entries>max_table or work>max_work:
            raise SeparatorLimit('separator width/work cap exceeded')
        # Output allocation is live while its input factors still exist.
        peak_live=max(peak_live,live+(1<<len(out)))
        if peak_live>max_live:raise SeparatorLimit('contraction live-entry cap exceeded')
        peak=max(peak,entries);pos={v:i for i,v in enumerate(union)}
        projections=tuple(tuple(pos[v] for v in active[i]) for i in ids)
        ops.append((q,ids,next_id,union,out,projections));order.append(q)
        for i in ids:
            s=active.pop(i);live-=1<<len(s)
            for v in s:by_var[v].remove(i)
        for v in out:
            adj[v].remove(q);adj[v].update(w for w in out if w!=v)
            by_var[v].add(next_id)
        del adj[q];del by_var[q]
        active[next_id]=out;live+=1<<len(out);next_id+=1
    if any(active.values()):raise AssertionError('uncontracted variables')
    work+=len(active)
    if work>max_work:raise SeparatorLimit('residual product work cap exceeded')
    cert={'input_scopes':[list(s) for s in scopes],'elimination_order':order,
          'separators':[list(op[3]) for op in ops]}
    cert['sha256']=sha256(json.dumps(cert,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    metrics={'variables':len(order),'elimination_steps':len(ops),'peak_table_entries':peak,
             'peak_separator_width':(peak-1).bit_length(),'peak_live_entries':peak_live,
             'estimated_ring_products':work,'input_factors':len(scopes)}
    return _Plan(tuple(ops),tuple(active),metrics,cert)


def _contract(factors,plan,max_bits):
    active={i:f.values for i,f in enumerate(factors)}
    for q,ids,output,union,out,projections in plan.operations:
        values=[active[i] for i in ids];pivot=union.index(q);low=(1<<pivot)-1
        table=[]
        # Insert a zero bit for eliminated variable, then sum both branches.
        for a in range(1<<len(out)):
            word=(a&low)|((a&~low)<<1);total=_ZERO
            for b in (word,word|(1<<pivot)):
                v=_ONE
                for tab,positions in zip(values,projections):
                    v=_product(v,tab[_project(b,positions)])
                    if v==_ZERO:break
                    if any(abs(x).bit_length()>max_bits for x in v):
                        raise SeparatorLimit('intermediate coefficient cap exceeded')
                total=_add(total,v)
            if any(abs(x).bit_length()>max_bits for x in total):raise SeparatorLimit('coefficient cap exceeded')
            table.append(total)
        for i in ids:del active[i]
        active[output]=tuple(table)
    result=_ONE
    for i in plan.residual:
        result=_product(result,active[i][0])
        if any(abs(x).bit_length()>max_bits for x in result):raise SeparatorLimit('final coefficient cap exceeded')
    return result


class SeparatorTensorSimulator:
    """Bounded, exact generic connected-circuit query engine."""
    def __init__(self,n,*,max_table_entries=65536,max_live_entries=262144,
                 max_work=20_000_000,max_coefficient_bits=32768,max_steps=100000,
                 max_variables=4096,max_plans=32,max_sample_queries=4096):
        limits=(n,max_table_entries,max_live_entries,max_work,max_coefficient_bits,max_steps,
                max_variables,max_plans,max_sample_queries)
        if any(type(x) is not int for x in limits) or not (
            1<=n<=256 and 2<=max_table_entries<=1048576 and
            max_table_entries<=max_live_entries<=4194304 and 1<=max_work<=1000000000 and
            32<=max_coefficient_bits<=131072 and 1<=max_steps<=100000 and
            1<=max_variables<=65536 and 1<=max_plans<=256 and 1<=max_sample_queries<=65536):
            raise ValueError('separator resource budget')
        self.n=n;self.max_table_entries=max_table_entries;self.max_live_entries=max_live_entries
        self.max_work=max_work;self.max_coefficient_bits=max_coefficient_bits
        self.max_steps=max_steps;self.max_variables=max_variables;self.max_plans=max_plans
        self.max_sample_queries=max_sample_queries
        self.steps=0;self._vars=0;self._hadamards=0;self._wires=[(-1,0)]*n
        self._factors=[];self._gate_entries=0;self._plans=OrderedDict();self._last_plan=None
        self._plan_builds=0;self._plan_reuses=0;self._queries=0

    def gate(self,op,*wires):
        if type(op) is not str:raise ValueError('gate name')
        op=op.upper()
        if op not in GATE_ARITY or len(wires)!=GATE_ARITY[op] or any(type(q) is not int or not 0<=q<self.n for q in wires) or len(set(wires))!=len(wires) or self.steps>=self.max_steps:
            raise ValueError('gate domain')
        w=self._wires[:];f=None;new=False;h=False
        a=w[wires[0]]
        if op=='H':
            v=(self._vars,0);new=True;h=True
            f=_truth((a,v),lambda x,y:_ROOTS[4*x*y]);w[wires[0]]=v
        elif op in ('S','SDG','T','TDG','Z','Y'):
            k={'S':2,'SDG':-2,'T':1,'TDG':-1,'Z':4,'Y':4}[op]
            offset=2 if op=='Y' else 0
            f=_truth((a,),lambda x:_ROOTS[(k*x+offset)%8])
            if op=='Y':w[wires[0]]=(a[0],a[1]^1)
        elif op=='X':w[wires[0]]=(a[0],a[1]^1)
        elif op=='SWAP':w[wires[0]],w[wires[1]]=w[wires[1]],w[wires[0]]
        elif op in ('CZ','CCZ'):
            lits=tuple(w[i] for i in wires)
            f=_truth(lits,lambda *x:_MINUS_ONE if all(x) else _ONE)
        elif op in ('CX','CNOT','CCX'):
            controls=tuple(w[i] for i in wires[:-1]);target=wires[-1];b=w[target]
            if any(q<0 and not v for q,v in controls):pass
            elif all(q<0 for q,_ in controls):w[target]=(b[0],b[1]^1)
            else:
                v=(self._vars,0);new=True
                f=_truth(controls+(b,v),lambda *x:_ONE if x[-1]==(x[-2]^int(all(x[:-2]))) else _ZERO)
                w[target]=v
        else:raise AssertionError('unhandled gate')
        if new and self._vars>=self.max_variables:raise SeparatorLimit('path variable cap exceeded')
        if f is not None and self._gate_entries+len(f.values)>self.max_live_entries:
            raise SeparatorLimit('circuit tensor-entry cap exceeded')
        self._wires=w;self._vars+=int(new);self._hadamards+=int(h)
        if f is not None:self._factors.append(f);self._gate_entries+=len(f.values)
        self.steps+=1;self._plans.clear();self._last_plan=None
        return self

    def run(self,circuit):
        for g in circuit:
            if not isinstance(g,(tuple,list)) or not g:raise ValueError('gate row')
            self.gate(*g)
        return self

    def _evaluate(self,factors,fixed):
        factors=tuple(_restrict(f,fixed) for f in factors)
        scopes=tuple(f.scope for f in factors)
        plan=self._plans.get(scopes)
        if plan is None:
            plan=_build_plan(scopes,self.max_table_entries,self.max_live_entries,self.max_work)
            self._plan_builds+=1;self._plans[scopes]=plan
            if len(self._plans)>self.max_plans:self._plans.popitem(last=False)
        else:self._plan_reuses+=1;self._plans.move_to_end(scopes)
        value=_contract(factors,plan,self.max_coefficient_bits)
        self._last_plan=plan;self._queries+=1
        return value

    def _fixed(self,indices,values):
        fixed={}
        for q,b in zip(indices,values):
            v,f=self._wires[q];b^=f
            if v<0:
                if b:return None
            elif v in fixed and fixed[v]!=b:return None
            else:fixed[v]=b
        return fixed

    def basis_amplitude(self,index):
        if type(index) is not int or not 0<=index<1<<self.n:raise ValueError('basis index')
        fixed=self._fixed(range(self.n),((index>>q)&1 for q in range(self.n)))
        if fixed is None:return CZERO
        a=self._evaluate(self._factors,fixed)
        h=self._hadamards
        if h&1:a=_mul(a,(0,1,0,-1))
        return Cyclo(a,(h+1)//2)

    def basis_probabilities(self,indices):
        if not isinstance(indices,(tuple,list)) or len(indices)>4096:raise ValueError('basis query budget')
        if any(type(y) is not int or not 0<=y<1<<self.n for y in indices):raise ValueError('basis index')
        memo={}
        for y in indices:
            if y not in memo:
                a=self.basis_amplitude(y);memo[y]=a*a.conjugate()
        return [memo[y] for y in indices]

    def basis_probability(self,index):return self.basis_probabilities([index])[0]

    def _double(self,x,z,p):
        # Same circuit on bra and ket. Reuse output variables with the
        # exact bit flip imposed by X; every other bra path is independent.
        mapping={j:(self._vars+j,0) for j in range(self._vars)}
        for q,(v,f) in enumerate(self._wires):
            if v<0:
                if x>>q&1:return None
            else:mapping[v]=(v,(x>>q)&1)
        if 2*self._gate_entries+2*self.n+1>self.max_live_entries:
            raise SeparatorLimit('replica tensor-entry cap exceeded')
        factors=list(self._factors)+[_replica(f,mapping) for f in self._factors]
        for q,lit in enumerate(self._wires):
            k=(z>>q)&1
            factors.append(_truth((lit,),lambda b:_ROOTS[4*k*b]))
        factors.append(Factor((),(_ROOTS[2*p],)))
        return factors

    def pauli_expectation(self,x,z,p=None):
        if any(type(q) is not int or not 0<=q<1<<self.n for q in (x,z)):raise ValueError('physical Pauli mask')
        if p is None:p=(x&z).bit_count()&3
        if type(p) is not int or not 0<=p<=3 or (p+(x&z).bit_count())&1:raise ValueError('Hermitian Pauli phase')
        f=self._double(x,z,p)
        if f is None:return CZERO
        return Cyclo(self._evaluate(f,{}),self._hadamards)

    def marginal_probability(self,wires,bits):
        if not isinstance(wires,(tuple,list)) or len(set(wires))!=len(wires) or any(type(q) is not int or not 0<=q<self.n for q in wires):
            raise ValueError('marginal wires')
        if type(bits) is not int or not 0<=bits<1<<len(wires):raise ValueError('marginal bits')
        fixed=self._fixed(wires,((bits>>j)&1 for j in range(len(wires))))
        if fixed is None:return CZERO
        return Cyclo(self._evaluate(self._double(0,0,0),fixed),self._hadamards)

    def sample_z(self,count,*,seed=0):
        if type(count) is not int or not 1<=count<=10000 or type(seed) is not int or seed<0:raise ValueError('sampling domain')
        rng=Random(seed);cache={(0,0):CONE};out=[]
        for _ in range(count):
            index=0
            for q in range(self.n):
                key=(q+1,index)
                if key not in cache:
                    if len(cache)>=self.max_sample_queries:raise SeparatorLimit('sampling query cap exceeded')
                    cache[key]=self.marginal_probability(list(range(q+1)),index)
                p=cache[key];norm=cache[(q,index)]
                if not ExactFrameSimulator._choose_plus(p,norm,rng):
                    index|=1<<q
                    if (q+1,index) not in cache and len(cache)>=self.max_sample_queries:
                        raise SeparatorLimit('sampling query cap exceeded')
                    cache[(q+1,index)]=norm-p
            out.append(index)
        return out

    def norm_squared(self):
        # All admitted gate tensor definitions are exact unitary gates.
        # The independent doubled query pauli_expectation(0,0) checks
        # contraction as well, and may explicitly hit a resource limit.
        return CONE

    def metrics(self):
        return {'qubits':self.n,'steps':self.steps,'path_variables':self._vars,'hadamards':self._hadamards,
                'gate_factor_count':len(self._factors),'gate_factor_entries':self._gate_entries,
                'plan_builds':self._plan_builds,'plan_reuses':self._plan_reuses,'exact_queries':self._queries,
                'last_plan':None if self._last_plan is None else dict(self._last_plan.metrics)}

    def plan_certificate(self):
        return None if self._last_plan is None else json.loads(json.dumps(self._last_plan.certificate))
