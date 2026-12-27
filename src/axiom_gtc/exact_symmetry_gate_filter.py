"""Conserved Pauli subgroup and exact phase-power filtering for circuits.

The initial |0> state has Z generators. Clifford gates conjugate the
subgroup exactly; a diagonal non-Clifford gate retains the kernel of
the X-support restriction, including products of individually lost
generators. Final Z-only elements certify forbidden parity outputs.
No approximate symmetry detection. Nonzero queries use the exact
separator/quotient engine; zero queries need not build its graph.
"""
from hashlib import sha256
import json
from .exact_frame_simulator import Pauli,GATE_ARITY,CZERO
from .exact_separator_tensor import SeparatorTensorSimulator
from .exact_parity_quotient_tensor import ParityQuotientTensorSimulator

_DIAGONAL={'T':1,'TDG':-1,'S':2,'SDG':-2,'Z':4}
_POWERS={0:(),1:('T',),2:('S',),3:('T','S'),4:('Z',),5:('TDG','SDG'),6:('SDG',),7:('TDG',)}


def _validate(n,g):
    if not isinstance(g,(tuple,list)) or not g or type(g[0]) is not str:raise ValueError('gate row')
    op=g[0].upper();w=tuple(g[1:])
    if op=='P8' or op=='RZ8':
        if len(w)!=2 or type(w[0]) is not int or not 0<=w[0]<n or type(w[1]) is not int or not -4096<=w[1]<=4096:
            raise ValueError('phase power')
        return ('P8',*w)
    if op not in GATE_ARITY or len(w)!=GATE_ARITY[op] or len(set(w))!=len(w) or any(type(q) is not int or not 0<=q<n for q in w):
        raise ValueError('gate domain')
    return (op,*w)


def fold_phase_blocks(circuit,n):
    """Exact commuting phase exponents modulo eight / sign modulo two."""
    one={};multi={};out=[]
    def flush():
        for q,k in sorted(one.items()):
            out.extend((g,q) for g in _POWERS[k%8])
        for (g,w),k in sorted(multi.items()):
            if k&1:out.append((g,*w))
        one.clear();multi.clear()
    for row in circuit:
        op,*w=_validate(n,row)
        if op in _DIAGONAL:one[w[0]]=one.get(w[0],0)+_DIAGONAL[op]
        elif op=='P8':one[w[0]]=one.get(w[0],0)+w[1]
        elif op in ('CZ','CCZ'):
            k=(op,tuple(sorted(w)));multi[k]=multi.get(k,0)+1
        else:flush();out.append((op,*w))
    flush();return tuple(out)


def conjugate_forward(v,op,*w):
    x,z,p=v.x,v.z,v.p;q=w[0];a=1<<q
    if op=='H':
        u=int(bool(x&a));t=int(bool(z&a));x=(x&~a)|(t<<q);z=(z&~a)|(u<<q);p+=2*u*t
    elif op in ('S','SDG'):
        if x&a:z^=a;p+=1 if op=='S' else 3
    elif op in ('X','Y','Z'):
        if (op in ('X','Y') and bool(z&a))^(op in ('Z','Y') and bool(x&a)):p+=2
    elif op in ('CX','CNOT'):
        b=1<<w[1]
        if x&a:x^=b
        if z&b:z^=a
    elif op=='CZ':
        b=1<<w[1];u=bool(x&a);t=bool(x&b)
        if u:z^=b
        if t:z^=a
        p+=2*int(u and t)
    elif op=='SWAP':
        b=1<<w[1]
        if bool(x&a)!=bool(x&b):x^=a|b
        if bool(z&a)!=bool(z&b):z^=a|b
    else:raise ValueError('forward Clifford')
    return Pauli(x,z,p)


def _kernel_x(rows,q):
    bit=1<<q;pivot=next((v for v in rows if v.x&bit),None)
    if pivot is None:return rows
    return [v@pivot if v.x&bit else v for v in rows if v is not pivot]


def _diagonal(rows):
    pivots={};out=[]
    for v in rows:
        for i,r in sorted(pivots.items(),reverse=True):
            if v.x>>i&1:v=v@r
        if v.x:pivots[v.x.bit_length()-1]=v
        else:
            if v.p&1 or not v.z:raise AssertionError('stabilizer independence/sign')
            out.append((v.z,v.p//2))
    return tuple(out)


def _restricted_constraints(rows,unobserved):
    # Parity equations restricted to observed wires: take kernel of
    # their unobserved support, carrying right-hand-side bits.
    pivots={};out=[]
    for mask,b in rows:
        m=mask&unobserved
        for i,(r,s,c) in sorted(pivots.items(),reverse=True):
            if m>>i&1:m^=r;mask^=s;b^=c
        if m:pivots[m.bit_length()-1]=(m,mask,b)
        else:out.append((mask,b))
    return out


class ConservedSymmetrySimulator:
    """Lazy exact route with certified zero amplitude/probability/Pauli."""
    def __init__(self,n,*,backend='parity-quotient',**limits):
        if type(n) is not int or not 1<=n<=256:raise ValueError('qubit count')
        classes={'separator':SeparatorTensorSimulator,'parity-quotient':ParityQuotientTensorSimulator}
        if backend not in classes:raise ValueError('symmetry backend')
        self.n=n;self._class=classes[backend];self._limits=limits;self._backend_name=backend
        # Validate all backend budgets without allocating a circuit graph.
        self._class(n,**limits)
        self._original=[];self._folded=None;self._engine=None
        self._rows=None;self._constraints=None;self._zero_basis=0;self._zero_pauli=0;self._zero_marginal=0

    def gate(self,op,*w):
        g=_validate(self.n,(op,*w))
        if len(self._original)>=self._limits.get('max_steps',100000):raise ValueError('circuit step cap')
        self._original.append(g);self._folded=None;self._engine=None
        return self

    def run(self,circuit):
        for g in circuit:
            if not isinstance(g,(list,tuple)) or not g:raise ValueError('gate row')
            self.gate(*g)
        return self

    def _prepare(self):
        if self._folded is not None:return
        g=fold_phase_blocks(self._original,self.n)
        if len(g)>self._limits.get('max_steps',100000):raise ValueError('folded step cap')
        rows=[Pauli(0,1<<q) for q in range(self.n)]
        for op,*w in g:
            if op in ('T','TDG'):
                rows=_kernel_x(rows,w[0])
            elif op in ('CCZ','CCX'):
                if op=='CCX':rows=[conjugate_forward(v,'H',w[2]) for v in rows]
                for q in w:rows=_kernel_x(rows,q)
                if op=='CCX':rows=[conjugate_forward(v,'H',w[2]) for v in rows]
            elif op in ('H','S','SDG','X','Y','Z','CX','CNOT','CZ','SWAP'):
                rows=[conjugate_forward(v,op,*w) for v in rows]
            else:raise AssertionError('folded gate')
        self._folded=g;self._rows=tuple(rows);self._constraints=_diagonal(rows)

    def _compile(self):
        self._prepare()
        if self._engine is None:self._engine=self._class(self.n,**self._limits).run(self._folded)
        return self._engine

    def _basis_allowed(self,y):
        self._prepare()
        return all((y&m).bit_count()%2==b for m,b in self._constraints)

    def basis_amplitude(self,index):
        if type(index) is not int or not 0<=index<1<<self.n:raise ValueError('basis index')
        if not self._basis_allowed(index):self._zero_basis+=1;return CZERO
        return self._compile().basis_amplitude(index)

    def basis_probabilities(self,indices):
        if not isinstance(indices,(tuple,list)) or len(indices)>4096 or any(type(y) is not int or not 0<=y<1<<self.n for y in indices):raise ValueError('basis query')
        allowed=[y for y in indices if self._basis_allowed(y)]
        self._zero_basis+=len(indices)-len(allowed)
        values=iter(self._compile().basis_probabilities(allowed)) if allowed else iter(())
        return [next(values) if self._basis_allowed(y) else CZERO for y in indices]

    def basis_probability(self,index):return self.basis_probabilities([index])[0]

    def pauli_expectation(self,x,z,p=None):
        if any(type(q) is not int or not 0<=q<1<<self.n for q in (x,z)):raise ValueError('Pauli mask')
        if p is None:p=(x&z).bit_count()&3
        if type(p) is not int or not 0<=p<=3 or (p+(x&z).bit_count())&1:raise ValueError('Hermitian phase')
        self._prepare();v=Pauli(x,z,p)
        if any(v.anticommutes(r) for r in self._rows):self._zero_pauli+=1;return CZERO
        return self._compile().pauli_expectation(x,z,p)

    def marginal_probability(self,wires,bits):
        if not isinstance(wires,(tuple,list)) or len(set(wires))!=len(wires) or any(type(q) is not int or not 0<=q<self.n for q in wires):
            raise ValueError('marginal wires')
        if type(bits) is not int or not 0<=bits<1<<len(wires):raise ValueError('marginal bits')
        self._prepare();obs=sum(1<<q for q in wires);word=sum(((bits>>i)&1)<<q for i,q in enumerate(wires))
        for m,b in _restricted_constraints(self._constraints,((1<<self.n)-1)^obs):
            if (m&word).bit_count()%2!=b:self._zero_marginal+=1;return CZERO
        return self._compile().marginal_probability(wires,bits)

    def sample_z(self,count,*,seed=0):return self._compile().sample_z(count,seed=seed)

    def certificate(self):
        self._prepare()
        data={'original_gates':[list(g) for g in self._original],'folded_gates':[list(g) for g in self._folded],
              'conserved_paulis':[[r.x,r.z,r.p] for r in self._rows],
              'diagonal_parity_constraints':[list(r) for r in self._constraints]}
        data['sha256']=sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return data

    def metrics(self):
        self._prepare()
        return {'qubits':self.n,'original_gates':len(self._original),'folded_gates':len(self._folded),
                'conserved_stabilizer_rank':len(self._rows),'diagonal_parity_rank':len(self._constraints),
                'basis_zero_bypasses':self._zero_basis,'pauli_zero_bypasses':self._zero_pauli,
                'marginal_zero_bypasses':self._zero_marginal,'backend_compiled':self._engine is not None,
                'backend':self._backend_name,'backend_metrics':self._engine.metrics() if self._engine else None}
