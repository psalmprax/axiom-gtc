"""Exact output-parametric affine path compiler for connected Clifford+T circuits.

Every H adds a binary path variable; reversible affine gates update wire
expressions, not tensors. Terminal equations are solved symbolically in the
requested output bits before any query. The remaining free H variables are
contracted in one reused bounded separator plan, with exact integer
cyclotomic arithmetic batched over output words. Unlike temporal separator
contraction, deterministic wire histories and output constraints do not occupy
separator axes. No floating point, truncation, or postselection approximation.
"""
from collections import defaultdict
from itertools import chain,combinations,product
from math import comb
import numpy as np
import hashlib,json
from .exact_frame_simulator import Cyclo,CZERO,_mul
from .exact_separator_tensor import _build_plan,SeparatorLimit

ROOTS=np.array(((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(-1,0,0,0),(0,-1,0,0),(0,0,-1,0),(0,0,0,-1)),dtype=np.int64)
# Bound any individual ring calculation by the total L1 history count.
_SAFE=1<<61
_ARITY={'H':1,'X':1,'Y':1,'Z':1,'S':1,'SDG':1,'T':1,'TDG':1,'CX':2,'CNOT':2,'SWAP':2,'CZ':2,'CCZ':3,'CCX':3}


def _indices(x):
    while x:
        b=x&-x;x^=b;yield b.bit_length()-1


def _affine_circuit(n,gates,initial):
    wires=[(0,(initial>>i)&1) for i in range(n)];phases=[];h=0
    for g in gates:
        if not isinstance(g,(tuple,list)) or not g or type(g[0])!=str:raise ValueError('gate row')
        name=g[0].upper();q=g[1:]
        if name not in _ARITY or len(q)!=_ARITY[name] or any(type(i)!=int or not 0<=i<n for i in q) or len(set(q))!=len(q):raise ValueError('unsupported/non-affine gate or wire domain')
        a=wires[q[0]]
        if name=='H':
            v=(1<<h,0);h+=1;phases.append((4,(a,v)));wires[q[0]]=v
        elif name in ('S','SDG','T','TDG','Z','Y'):
            k={'S':2,'SDG':-2,'T':1,'TDG':-1,'Z':4,'Y':4}[name];phases.append((k,(a,)))
            if name=='Y':phases.append((2,()));wires[q[0]]=(a[0],a[1]^1)
        elif name=='X':wires[q[0]]=(a[0],a[1]^1)
        elif name in ('CX','CNOT'):
            b=wires[q[1]];wires[q[1]]=(a[0]^b[0],a[1]^b[1])
        elif name=='SWAP':wires[q[0]],wires[q[1]]=wires[q[1]],wires[q[0]]
        elif name in ('CZ','CCZ'):phases.append((4,tuple(wires[i] for i in q)))
        elif name=='CCX':
            # Exact Toffoli identity H_t CCZ H_t, no nonlinear path variable.
            target=q[2];u=(1<<h,0);v=(1<<(h+1),0);h+=2
            phases.extend(((4,(wires[target],u)),(4,(wires[q[0]],wires[q[1]],u)),(4,(u,v))))
            wires[target]=v
    return wires,phases,h


def _chart(wires,h):
    # Row equations: lhs(h-vars)=out-mask dot y XOR constant.
    piv={};constraints=[]
    for i,(mask,b) in enumerate(wires):
        out=1<<i
        while mask:
            p=mask.bit_length()-1
            if p not in piv:piv[p]=(mask,out,b);break
            m,o,c=piv[p];mask^=m;out^=o;b^=c
        if not mask and (out or b):constraints.append((out,b))
    free=[i for i in range(h) if i not in piv];repl={v:(1<<i,0,0) for i,v in enumerate(free)}
    for v,(mask,out,b) in sorted(piv.items()):
        f=0
        for i in _indices(mask^(1<<v)):
            a,c,d=repl[i];f^=a;out^=c;b^=d
        repl[v]=(f,out,b)
    return tuple(repl[i] for i in range(h)),tuple(constraints),tuple(free)


def _phase_chart(phases,repl):
    merged=defaultdict(int)
    for k,ops in phases:
        p=[];zero=False
        for mask,b in ops:
            f=o=0
            for i in _indices(mask):
                x,y,z=repl[i];f^=x;o^=y;b^=z
            if f==o==0:
                if b==0:zero=True;break
                continue  # Constant one: product identity.
            p.append((f,o,b))
        if not zero:merged[tuple(sorted(set(p)))]=(merged[tuple(sorted(set(p)))]+k)%8
    return tuple((v,k) for k,v in sorted(merged.items()) if v)


def _expand_phase(terms,cap):
    """Expand Boolean parity products modulo 8, not the 2^rank path space.

    XOR(l_1,...,l_m) = sum nonempty S (-2)^(|S|-1) prod(l_i).
    A coefficient divisible by 4 therefore keeps only singleton terms;
    arbitrary T phases keep at most triples. Output-only parities remain
    symbolic literals and do not enter the contraction graph.
    """
    merged=defaultdict(int);work=0
    for k,ops in terms:
        d=3-(k&-k).bit_length()+1
        lists=[];estimate=1
        for f,o,b in ops:
            lits=[(1<<i,0,0) for i in _indices(f)]
            if o or b:lits.append((0,o,b))
            count=sum(comb(len(lits),j) for j in range(1,min(d,len(lits))+1));estimate*=count
            if work+estimate>cap:raise SeparatorLimit('phase expansion cap')
            pieces=[]
            for j in range(1,min(d,len(lits))+1):pieces.extend(((-2)**(j-1),q) for q in combinations(lits,j))
            lists.append(pieces)
        work+=estimate
        if work>cap:raise SeparatorLimit('phase expansion cap')
        for path in product(*lists):
            coef=k;lit=set()
            for a,q in path:coef*=a;lit.update(q)
            if coef%8==0:continue
            if any((f,o,b^1) in lit for f,o,b in lit):continue
            lit.discard((0,0,1));key=tuple(sorted(lit));merged[key]=(merged[key]+coef)%8
    return tuple((v,k) for k,v in sorted(merged.items()) if v),work


def verify_terminal_certificate(wires,replacements,constraints,free,n):
    """Independent exact linear certificate checker, no pivot solver replay."""
    h=len(replacements);r=len(free)
    if len(set(free))!=r or any(not 0<=v<h for v in free):return False
    if any(type(f)!=int or type(o)!=int or type(b)!=int or not(0<=f<1<<r and 0<=o<1<<n and b in (0,1)) for f,o,b in replacements):return False
    if any(replacements[v]!=(1<<i,0,0) for i,v in enumerate(free)):return False
    # Rank of original output mask map, independently ascending low pivots.
    def basis(xs):
        p={}
        for v in xs:
            while v:
                k=v&-v
                if k not in p:p[k]=v;break
                v^=p[k]
        return p
    if len(basis(m for m,_ in wires))!=h-r:return False
    # Constraint space must have exactly the terminal map deficiency and
    # contain only true original linear dependencies, including constants.
    cb=basis((o|(b<<n)) for o,b in constraints)
    if len(cb)!=n-(h-r):return False
    for o,b in constraints:
        x=y=0
        for i in _indices(o):m,c=wires[i];x^=m;y^=c
        if x or y!=b:return False
    for i,(mask,b) in enumerate(wires):
        f=0;o=1<<i
        for j in _indices(mask):a,c,d=replacements[j];f^=a;o^=c;b^=d
        if f:return False
        v=o|(b<<n)
        while v:
            k=v&-v
            if k not in cb:return False
            v^=cb[k]
    return True


def _scope(ops):
    m=0
    for f,_,_ in ops:m|=f
    return tuple(_indices(m))


def _phase_tables(terms,scope):
    """Precompute each operand's parity on local free variables once."""
    n=len(scope);by={v:n-1-i for i,v in enumerate(scope)};vals=[]
    for k,ops in terms:
        local=[]
        for f,o,b in ops:
            mask=sum(1<<by[i] for i in _indices(f));par=np.array([(mask&i).bit_count()&1 for i in range(1<<n)],dtype=np.uint8)
            local.append((par,o,b))
        vals.append((k,local))
    return vals


def _evaluate_factor(sc,compiled,words):
    B=len(words);N=1<<len(sc);p=np.zeros((B,N),np.uint8)
    for k,ops in compiled:
        q=np.ones((B,N),np.uint8)
        for local,o,b in ops:
            y=np.array([((o&w).bit_count()&1)^b for w in words],np.uint8)
            q&=local[None,:]^y[:,None]
        p+=k*q  # k in 0..7, uint8 overflow is safe modulo 8.
    return ROOTS[p&7].reshape((B,)+(2,)*len(sc)+(4,))


def _ring_mul(a,b,bound):
    if bound>_SAFE:
        if a.dtype!=object:a=a.astype(object)
        if b.dtype!=object:b=b.astype(object)
    a0,a1,a2,a3=(a[...,i] for i in range(4));b0,b1,b2,b3=(b[...,i] for i in range(4))
    return np.stack((a0*b0-a1*b3-a2*b2-a3*b1,a0*b1+a1*b0-a2*b3-a3*b2,a0*b2+a1*b1+a2*b0-a3*b3,a0*b3+a1*b2+a2*b1+a3*b0),axis=-1)


def _contract_batch(values,scopes,plan,words):
    active={i:(a,1) for i,a in enumerate(values)};batches=len(words);big=0
    for q,ids,output,union,out,_ in plan.operations:
        acc=None;bound=1
        for i in ids:
            a,B=active.pop(i);bound*=B;v=a.reshape((batches,)+tuple(2 if x in scopes[i] else 1 for x in union)+(4,))
            acc=v if acc is None else _ring_mul(acc,v,bound)
        if acc is None:raise AssertionError('free axis missing')
        bound*=2
        if bound>_SAFE and acc.dtype!=object:acc=acc.astype(object)
        acc=np.broadcast_to(acc,(batches,)+(2,)*len(union)+(4,))
        v=np.take(acc,0,axis=1+union.index(q))+np.take(acc,1,axis=1+union.index(q))
        big+=int(v.dtype==object);active[output]=(v,bound);scopes[output]=out
    acc=None;bound=1
    for i in plan.residual:
        a,B=active[i];bound*=B;acc=a if acc is None else _ring_mul(acc,a,bound)
    if acc is None:acc=np.broadcast_to(ROOTS[0],(batches,4))
    return acc.reshape((batches,4)),big


class AffinePathBatchSimulator:
    def __init__(self,n,circuit,initial=0,*,max_table_entries=65536,max_live_entries=262144,max_work=20_000_000,max_hadamards=4096,max_steps=100000,max_queries=4096):
        args=(n,initial,max_table_entries,max_live_entries,max_work,max_hadamards,max_steps,max_queries)
        if any(type(x)!=int for x in args) or not(1<=n<=256 and 0<=initial<1<<n and 2<=max_table_entries<=1048576 and max_table_entries<=max_live_entries<=4194304 and 1<=max_work<=1000000000 and 1<=max_hadamards<=16384 and 1<=max_steps<=100000 and 1<=max_queries<=65536):raise ValueError('affine path resource budget')
        gates=list(circuit)
        if len(gates)>max_steps:raise SeparatorLimit('step cap')
        planned=sum((1 if g[0].upper()=='H' else 2 if g[0].upper()=='CCX' else 0) for g in gates if isinstance(g,(tuple,list)) and g and type(g[0]) is str)
        if planned>max_hadamards:raise SeparatorLimit('Hadamard path cap')
        wires,phases,h=_affine_circuit(n,gates,initial)
        if h>max_hadamards:raise SeparatorLimit('Hadamard path cap')
        repl,constraints,free=_chart(wires,h)
        if not verify_terminal_certificate(wires,repl,constraints,free,n):raise AssertionError('terminal chart certificate failed')
        transformed=_phase_chart(phases,repl);candidates=[('factored parity',transformed)];expansion_work=0;verification_work=0;expanded_verified=False
        try:
            expanded,expansion_work=_expand_phase(transformed,min(200_000,max_work))
            from .mod8_phase_certificate import verify_mod8_phase_expansion
            expanded_verified,verification_work=verify_mod8_phase_expansion(transformed,expanded,min(5_000_000,max_work))
            if expanded_verified:candidates.append(('mod-8 multilinear',expanded))
        except SeparatorLimit:pass
        routes=[];refusals=[]
        for route,terms in candidates:
            grouped=defaultdict(list)
            for k,ops in terms:grouped[_scope(ops)].append((k,ops))
            represented=set(chain.from_iterable(grouped))
            for v in range(len(free)):
                if v not in represented:grouped[(v,)]=[]
            scopes=tuple(sorted(grouped))
            try:
                # Include phase construction rather than hide its work in query timing.
                phase_work=sum((1<<len(s))*max(1,sum(len(o)+1 for _,o in grouped[s])) for s in scopes)
                if phase_work>max_work or any(1<<len(s)>max_table_entries for s in scopes):raise SeparatorLimit('affine phase construction cap')
                plan=_build_plan(scopes,max_table_entries,max_live_entries,max_work)
                if phase_work+plan.metrics['estimated_ring_products']>max_work:raise SeparatorLimit('affine phase construction work cap')
            except SeparatorLimit as exc:refusals.append(str(exc));continue
            routes.append((phase_work+plan.metrics['estimated_ring_products'],plan.metrics['peak_table_entries'],route,grouped,scopes,plan,phase_work,len(terms)))
        if not routes:raise SeparatorLimit('affine routes refused: '+', '.join(refusals))
        _,_,route,grouped,scopes,plan,phase_work,nterms=min(routes,key=lambda v:v[:3])
        self.n=n;self.initial=initial;self.gates=len(gates);self.h=h;self.wires=wires;self.repl=repl;self.constraints=constraints;self.free=free;self.scopes=scopes;self.plan=plan;self.tables=[_phase_tables(grouped[s],s) for s in scopes];self.phase_work=phase_work;self.max_work=max_work;self.max_live=max_live_entries;self.max_queries=max_queries;self.big=0;self.queries=0;self.batch=0;self.route=route;self.expansion_work=expansion_work;self.phase_terms=len(transformed);self.selected_terms=nterms;self.refusals=refusals;self.expanded_verified=expanded_verified;self.verification_work=verification_work;self.factored_digest=hashlib.sha256(json.dumps(transformed,separators=(',',':')).encode()).hexdigest();self.selected_digest=hashlib.sha256(json.dumps([(k,o) for s in scopes for k,o in grouped[s]],separators=(',',':')).encode()).hexdigest()
    def basis_amplitudes(self,indices):
        if not isinstance(indices,(tuple,list)) or len(indices)>self.max_queries or any(type(x)!=int or not 0<=x<1<<self.n for x in indices):raise ValueError('basis query budget/domain')
        valid=[i for i,y in enumerate(indices) if all((o&y).bit_count()%2==b for o,b in self.constraints)];out=[CZERO]*len(indices)
        if not valid:return out
        work=self.phase_work+self.plan.metrics['estimated_ring_products'];live=self.plan.metrics['peak_live_entries'];batch=max(1,min(256,self.max_work//max(1,work),self.max_live//max(1,live)))
        for i in range(0,len(valid),batch):
            ids=valid[i:i+batch];words=[indices[j] for j in ids];vals=[_evaluate_factor(s,t,words) for s,t in zip(self.scopes,self.tables)];coef,big=_contract_batch(vals,dict(enumerate(self.scopes)),self.plan,words);self.big+=big;self.batch+=1
            for j,c in zip(ids,coef):
                a=tuple(int(x) for x in c)
                if self.h&1:a=_mul(a,(0,1,0,-1))
                out[j]=Cyclo(a,(self.h+1)//2)
        self.queries+=len(indices);return out
    def basis_amplitude(self,index):return self.basis_amplitudes([index])[0]
    def basis_probabilities(self,indices):return [a*a.conjugate() for a in self.basis_amplitudes(indices)]
    def basis_probability(self,index):return self.basis_probabilities([index])[0]
    def certificate(self):
        return {'qubits':self.n,'initial':self.initial,'hadamards':self.h,'terminal_rank':self.h-len(self.free),'free_path_variables':len(self.free),'paths_per_admitted_target':1<<len(self.free),'output_constraints':[list(v) for v in self.constraints],'free_hadamard_indices':list(self.free),'output_wire_forms':[list(v) for v in self.wires],'path_replacements':[list(v) for v in self.repl],'separator':self.plan.certificate,'phase_route':self.route,'factored_phase_sha256':self.factored_digest,'selected_phase_sha256':self.selected_digest,'expanded_polynomial_verified':self.expanded_verified,'scope':'exact basis amplitudes/probabilities of Clifford+T/CCZ/CCX circuits via affine path chart; computational basis input only'}
    def metrics(self):return {**self.plan.metrics,'qubits':self.n,'gates':self.gates,'hadamards':self.h,'terminal_rank':self.h-len(self.free),'free_paths':len(self.free),'phase_work':self.phase_work,'queries':self.queries,'batches':self.batch,'arbitrary_integer_separators':self.big,'compiled_plans':1,'phase_route':self.route,'factored_phase_terms':self.phase_terms,'selected_phase_terms':self.selected_terms,'phase_expansion_paths':self.expansion_work,'phase_verification_products':self.verification_work,'expanded_polynomial_verified':self.expanded_verified,'other_route_refusal':self.refusals}
