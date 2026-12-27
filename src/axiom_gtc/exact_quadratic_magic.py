"""Exact Clifford quadratic Gauss integration behind a rank-reduced magic chart.

First remove deterministic circuit paths with R14's output-parametric GF(2)
chart. Then discover independent non-Clifford parity coordinates. Even when
magic T parities are dense over hundreds of free H paths, only their binary
rank needs enumeration. Integrate every other Clifford variable analytically
by exact odd-quadratic or parity-constrained pair Gauss identities. Arbitrary
integer cyclotomic output; no tensor or statevector for the Clifford sector.
"""
from collections import defaultdict
import hashlib,json
import numpy as np
from .exact_affine_path_batch import _affine_circuit,_chart,_phase_chart,verify_terminal_certificate,_indices
from .exact_frame_simulator import Cyclo,CZERO,_mul
from .exact_separator_tensor import SeparatorLimit

_ROOTS=((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(-1,0,0,0),(0,-1,0,0),(0,0,-1,0),(0,0,0,-1))


def _clifford(k,ops):return not ops or (k%2==0 and len(ops)==1) or (k%4==0 and len(ops)<=2)

def _magic_chart(terms,free,rank_cap):
    piv={};rows=[]
    for k,ops in terms:
        if _clifford(k,ops):continue
        for f,_,_ in ops:
            x=f
            while x:
                i=x.bit_length()-1
                if i not in piv:
                    piv[i]=x;rows.append((f,0))
                    if len(rows)>rank_cap:raise SeparatorLimit('magic rank cap')
                    break
                x^=piv[i]
    repl,constraints,inert=_chart(rows,free);rank=len(rows)
    if constraints or not verify_terminal_certificate(rows,repl,constraints,inert,rank):raise AssertionError('magic chart certificate')
    out=[]
    for k,ops in terms:
        xx=[]
        for f,o,b in ops:
            g=0;p=o<<rank
            for i in _indices(f):a,c,d=repl[i];g^=a;p^=c;b^=d
            xx.append((g,p,b))
        if not _clifford(k,ops) and any(g for g,_,_ in xx):raise AssertionError('non-Clifford inactive dependency')
        out.append((k,tuple(xx)))
    return out,rank,len(inert),rows,repl,inert


class _Quadratic:
    def __init__(self,n,work_cap):
        self.n=n;self.live=(1<<n)-1;self.a=[0]*n;self.u=[0]*n;self.adj=[0]*n;self.scalar=[];self.constraints=[];self.odd_plus=0;self.odd_minus=0;self.twos=0;self.events=[];self.work=0;self.work_cap=work_cap
    def _charge(self,q):
        self.work+=q
        if self.work>self.work_cap:raise SeparatorLimit('quadratic Gauss arithmetic work cap')
    def parity(self,k,g,p,b):
        k%=8
        if not k:return
        if k%2:raise AssertionError('odd Clifford phase')
        if g&~self.live:raise AssertionError('eliminated variable reused')
        a=k//2
        if p or b:self.scalar.append((k,((p,b),)))
        self._charge(g.bit_count()+1)
        for i in _indices(g):
            self.a[i]=(self.a[i]+a*(1-2*b))%4
            if a&1:self.u[i]^=p;self.adj[i]^=g^(1<<i)
    def product(self,g,p,b,h,q,c):
        if (g|h)&~self.live:raise AssertionError('eliminated variable reused')
        self._charge(g.bit_count()+h.bit_count()+1)
        if (p or b) and (q or c):self.scalar.append((4,((p,b),(q,c))))
        for i in _indices(g):self.a[i]=(self.a[i]+2*c)%4;self.u[i]^=q;self.adj[i]^=h&~(1<<i)
        for i in _indices(h):self.a[i]=(self.a[i]+2*b)%4;self.u[i]^=p;self.adj[i]^=g&~(1<<i)
        for i in _indices(g&h):self.a[i]^=2
    def add(self,k,ops):
        if not any(g for g,_,_ in ops):self.scalar.append((k,tuple((p,b) for _,p,b in ops)));return
        if len(ops)==1:self.parity(k,*ops[0]);return
        if len(ops)==2 and k%8==4:self.product(*ops[0],*ops[1]);return
        raise AssertionError('nonquadratic inactive phase')
    def remove(self,i):
        n=self.adj[i];self.live^=1<<i
        for j in _indices(n):self.adj[j]^=1<<i
        self.adj[i]=0;self.a[i]=0;self.u[i]=0;self._charge(n.bit_count()+1)
    def step(self,i):
        a=self.a[i];u=self.u[i];g=self.adj[i]
        if a&1:
            self.events.append(('odd',i,a,u,g));self.odd_plus+=a==1;self.odd_minus+=a==3
            self.remove(i);self.parity(-2*a,g,u,0)
        elif g:
            j=min(_indices(g),key=lambda j:(self.adj[j].bit_count(),j));aj=self.a[j];uj=self.u[j];h=self.adj[j]^(1<<i);g^=1<<j
            self.events.append(('pair',i,j,a,u,g,aj,uj,h));self.twos+=1;self.remove(i);self.remove(j)
            # sum over x fixes y to (g·rest) xor (u·params) xor a/2.
            self.parity(2*aj,g,u,a//2);self.product(g,u,a//2,h,uj,0)
        else:
            self.events.append(('isolated',i,a,u));self.twos+=1;self.remove(i);self.constraints.append((u,a//2))
    def run(self):
        while self.live:
            i=min(_indices(self.live),key=lambda i:(self.adj[i].bit_count(),not bool(self.a[i]&1),i));self.step(i)
        return self


def _scalar_clean(terms):
    d=defaultdict(int)
    for k,ops in terms:
        k%=8
        if not k:continue
        s=set(ops)
        if (0,0) in s or any((p,b^1) in s for p,b in s):continue
        s.discard((0,1));key=tuple(sorted(s));d[key]=(d[key]+k)%8
    return tuple((v,k) for k,v in sorted(d.items()) if v)


def _prefactor(plus,minus,twos):
    # (1+i)^plus (1-i)^minus = sqrt(2)^odd omega^(plus-minus).
    odd=plus+minus;value=_ROOTS[(plus-minus)%8];s=twos+odd//2
    if odd&1:value=_mul(value,(0,1,0,-1))
    return tuple(v<<s for v in value)


class QuadraticMagicSimulator:
    def __init__(self,n,circuit,initial=0,*,max_magic_rank=16,max_inert=2048,max_work=20_000_000,max_active_work=50_000_000,max_steps=100000,max_hadamards=4096,max_queries=4096,verify=True):
        args=(n,initial,max_magic_rank,max_inert,max_work,max_active_work,max_steps,max_hadamards,max_queries)
        if any(type(x)!=int for x in args) or not(1<=n<=256 and 0<=initial<1<<n and 0<=max_magic_rank<=20 and 1<=max_inert<=4096 and 1<=max_work<=1000000000 and 1<=max_active_work<=1000000000 and 1<=max_steps<=100000 and 1<=max_hadamards<=16384 and 1<=max_queries<=65536):raise ValueError('quadratic magic budget')
        gates=list(circuit)
        if len(gates)>max_steps:raise SeparatorLimit('step cap')
        planned=sum((1 if g[0].upper()=='H' else 2 if g[0].upper()=='CCX' else 0) for g in gates if isinstance(g,(tuple,list)) and g and type(g[0]) is str)
        if planned>max_hadamards:raise SeparatorLimit('Hadamard path cap')
        wires,phases,h=_affine_circuit(n,gates,initial);repl,terminal,free=_chart(wires,h)
        if not verify_terminal_certificate(wires,repl,terminal,free,n):raise AssertionError('terminal chart certificate')
        terms=_phase_chart(phases,repl);transformed,k,j,rows,magic_repl,inert=_magic_chart(terms,len(free),max_magic_rank)
        if k>max_magic_rank:raise SeparatorLimit('magic rank cap')
        if j>max_inert:raise SeparatorLimit('quadratic inactive rank cap')
        q=_Quadratic(j,max_work)
        for a,b in transformed:q.add(a,b)
        q.run();scalar=_scalar_clean(q.scalar);pref=_prefactor(q.odd_plus,q.odd_minus,q.twos)
        active_mask=(1<<k)-1
        active_terms=sum(any(m&active_mask for m,b in ops) for _,ops in scalar);constraints=tuple(q.constraints)
        active_constraints=sum(bool(m&active_mask) for m,b in constraints)
        active_cells=sum(len(ops)+1 for _,ops in scalar if any(m&active_mask for m,b in ops))
        per_query=max(1,(1<<k)*(1+active_cells+active_constraints)+sum(len(ops)+1 for _,ops in scalar)+len(constraints))
        if per_query>max_active_work:raise SeparatorLimit('active phase evaluation work cap')
        self.n=n;self.initial=initial;self.gates=len(gates);self.h=h;self.free=len(free);self.k=k;self.j=j;self.terminal=terminal;self.scalar=scalar;self.constraints=constraints;self.pref=pref;self.events=q.events;self.qwork=q.work;self.per_query=per_query;self.active_terms=active_terms;self.max_active_work=max_active_work;self.max_queries=max_queries;self.queries=0;self.batches=0;self.verified=False;self.verify_work=0
        self.wires=wires;self.repl=repl;self.free_vars=free;self.magic_rows=rows;self.magic_repl=magic_repl;self.magic_inert=inert;self.transformed=transformed;self.odds=(q.odd_plus,q.odd_minus);self.twos=q.twos
        if verify:
            from .quadratic_magic_certificate import verify_quadratic_certificate
            self.verified,self.verify_work=verify_quadratic_certificate(j,transformed,self.events,self.scalar,self.constraints,self.odds,self.twos,max_work)
            if not self.verified:raise SeparatorLimit('independent Gauss certificate refused')
        # Precompute binary active parities only once. Rank is independently capped.
        self._ids=np.arange(1<<k,dtype=np.uint32);self._par=np.array([v.bit_count()%2 for v in range(1<<k)],dtype=np.uint8)
    def _eval_batch(self,words):
        m=(1<<self.k)-1;B=len(words);N=1<<self.k;phase=np.zeros((B,N),np.uint8);base=np.zeros((B,1),np.uint8);valid=np.ones((B,N),bool);base_valid=np.ones((B,1),bool)
        for a,ops in self.scalar:
            active=any(z&m for z,_ in ops);p=np.ones((B,N),np.uint8) if active else np.ones((B,1),np.uint8)
            for z,b in ops:
                yy=np.array([((z>>self.k&w).bit_count()%2)^b for w in words],np.uint8)[:,None]
                if z&m:yy=yy^self._par[self._ids & np.uint32(z&m)][None,:]
                p=p*yy
            if active:phase+=a*p
            else:base+=a*p
        for z,b in self.constraints:
            yy=np.array([((z>>self.k&w).bit_count()%2)^b for w in words],np.uint8)[:,None]
            if z&m:yy=yy^self._par[self._ids & np.uint32(z&m)][None,:]
            if z&m:valid&=yy==0
            else:base_valid&=yy==0
        phase+=base;phase&=7;valid&=base_valid;coef=[]
        for i in range(4):coef.append(np.count_nonzero((phase==i)&valid,axis=1)-np.count_nonzero((phase==i+4)&valid,axis=1))
        out=[]
        for z in zip(*coef):
            v=_mul(tuple(int(a) for a in z),self.pref)
            if self.h&1:v=_mul(v,(0,1,0,-1))
            out.append(Cyclo(v,(self.h+1)//2))
        return out
    def basis_amplitudes(self,indices):
        if not isinstance(indices,(tuple,list)) or len(indices)>self.max_queries or any(type(i)!=int or not 0<=i<1<<self.n for i in indices):raise ValueError('basis query domain/cap')
        ok=[i for i,w in enumerate(indices) if all((o&w).bit_count()%2==b for o,b in self.terminal)];out=[CZERO]*len(indices)
        # Bound actual batched arrays and arithmetic independently of user query count.
        batch=max(1,min(256,self.max_active_work//self.per_query,(1<<20)//(1<<self.k)))
        for i in range(0,len(ok),batch):
            ids=ok[i:i+batch];z=self._eval_batch([indices[j] for j in ids]);self.batches+=1
            for j,v in zip(ids,z):out[j]=v
        self.queries+=len(indices);return out
    def basis_amplitude(self,index):return self.basis_amplitudes([index])[0]
    def basis_probabilities(self,indices):return [a*a.conjugate() for a in self.basis_amplitudes(indices)]
    def basis_probability(self,index):return self.basis_probabilities([index])[0]
    def certificate(self):
        return {'qubits':self.n,'initial':self.initial,'hadamards':self.h,'terminal_rank':self.h-self.free,'magic_rank':self.k,'inactive_rank':self.j,'terminal_forms':self.wires,'terminal_replacements':self.repl,'terminal_constraints':self.terminal,'free_hadamard_indices':self.free_vars,'magic_rows':self.magic_rows,'magic_replacements':self.magic_repl,'magic_inactive_indices':self.magic_inert,'transformed_phases':self.transformed,'gauss_elimination':self.events,'residual_phases':self.scalar,'residual_constraints':self.constraints,'odd_counts':self.odds,'two_factors':self.twos,'independent_gauss_verified':self.verified}
    def metrics(self):return {'qubits':self.n,'gates':self.gates,'hadamards':self.h,'terminal_rank':self.h-self.free,'free_paths':self.free,'magic_rank':self.k,'inactive_rank':self.j,'active_paths_per_query':1<<self.k,'formal_paths_per_reachable_target':1<<self.free,'gauss_events':len(self.events),'odd_eliminations':sum(self.odds),'pair_eliminations':sum(e[0]=='pair' for e in self.events),'isolated_eliminations':sum(e[0]=='isolated' for e in self.events),'residual_phase_terms':len(self.scalar),'active_phase_terms':self.active_terms,'residual_constraints':len(self.constraints),'gauss_work':self.qwork,'verification_work':self.verify_work,'independent_gauss_verified':self.verified,'active_work_per_query':self.per_query,'queries':self.queries,'batches':self.batches}
