"""Exact bounded Clifford-frame sparse simulation over the eighth roots of unity.

State is U_C sum_b c_b |b>, with a bit-packed inverse Pauli tableau for U_C
and integer cyclotomic numerators with one common dyadic denominator. Clifford
gates update the inverse tableau only; T/TDG and CCZ act by exact conjugated
Pauli sums on the sparse frame state. A structured computational measurement
whose translation lies outside the affine support span is absorbed into the
Clifford frame (no redundant doubling). Other projections are exact and bound
checked. State identity is projective: the frame's global phase is not tracked.

This is a classical algorithm for structured Clifford+T circuits, not a
physical quantum computer or an arbitrary large-universal-circuit speedup.
"""
from dataclasses import dataclass
from random import Random

_ZERO=(0,0,0,0)
_ONE=(1,0,0,0)
_OMEGA=(0,1,0,0)
_OMEGA_DG=(0,0,0,-1)


def _add(a,b):
    return tuple(x+y for x,y in zip(a,b))

def _neg(a):
    return tuple(-x for x in a)

def _scale(a,k):
    return tuple(x*k for x in a)

def _mul(a,b):
    # ω^4 = -1.
    out=[0,0,0,0]
    for i,x in enumerate(a):
        if not x:continue
        for j,y in enumerate(b):
            if y:
                k=i+j;out[k&3]+=x*y if k<4 else -x*y
    return tuple(out)

def _conj(a):
    # ω^-1=-ω^3, ω^-2=-ω^2, ω^-3=-ω.
    return (a[0],-a[3],-a[2],-a[1])

def _iphase(a,p):
    p&=3
    if p==0:return a
    if p==1:return (-a[2],-a[3],a[0],a[1])
    if p==2:return _neg(a)
    return (a[2],a[3],-a[0],-a[1])


@dataclass(frozen=True)
class Cyclo:
    """Exact (a+bω+cω²+dω³)/2^exp, ω=e^(iπ/4)."""
    coeffs: tuple
    exp: int=0

    def __post_init__(self):
        a=tuple(self.coeffs);e=self.exp
        if len(a)!=4 or any(type(x) is not int for x in a) or type(e) is not int or e<0:
            raise ValueError('cyclotomic domain')
        if a==_ZERO:e=0
        while e and all(x%2==0 for x in a):
            a=tuple(x//2 for x in a);e-=1
        object.__setattr__(self,'coeffs',a);object.__setattr__(self,'exp',e)

    def __add__(self,other):
        if not isinstance(other,Cyclo):return NotImplemented
        e=max(self.exp,other.exp)
        return Cyclo(_add(_scale(self.coeffs,1<<(e-self.exp)),_scale(other.coeffs,1<<(e-other.exp))),e)
    def __neg__(self):return Cyclo(_neg(self.coeffs),self.exp)
    def __sub__(self,other):return self+(-other)
    def __mul__(self,other):
        if type(other) is int:return Cyclo(_scale(self.coeffs,other),self.exp)
        if not isinstance(other,Cyclo):return NotImplemented
        return Cyclo(_mul(self.coeffs,other.coeffs),self.exp+other.exp)
    __rmul__=__mul__
    def conjugate(self):return Cyclo(_conj(self.coeffs),self.exp)
    def dyadic(self,p):
        if type(p) is not int:raise ValueError('dyadic exponent')
        return Cyclo(self.coeffs,self.exp+p) if self.exp+p>=0 else Cyclo(_scale(self.coeffs,1<<(-self.exp-p)),0)
    def real_sign(self):
        a,b,c,d=self.coeffs
        if c or b!=-d:raise ValueError('not exactly real')
        # Real value (a+b sqrt(2))/2^exp. Compare signs without floating.
        if a==0:return (b>0)-(b<0)
        if b==0:return (a>0)-(a<0)
        if (a>0)==(b>0):return 1 if a>0 else -1
        return (1 if a>0 else -1) if a*a>2*b*b else (1 if b>0 else -1)
    def __complex__(self):
        # Numeric view only; exact comparisons never use this conversion.
        a,b,c,d=(x/(1<<self.exp) for x in self.coeffs);r=2**-.5
        return complex(a+r*(b-d),c+r*(b+d))
    def json(self):return {'coeffs':list(self.coeffs),'exp':self.exp}


CZERO=Cyclo(_ZERO)
CONE=Cyclo(_ONE)


@dataclass(frozen=True)
class Pauli:
    """i^p X^x Z^z, with index bit0 the LSB physical qubit."""
    x: int
    z: int
    p: int=0

    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in (self.x,self.z,self.p)):
            raise ValueError('Pauli domain')
        object.__setattr__(self,'p',self.p&3)
    def __matmul__(self,b):
        return Pauli(self.x^b.x,self.z^b.z,(self.p+b.p+2*((self.z&b.x).bit_count()&1))&3)
    def anticommutes(self,b):
        return ((self.x&b.z).bit_count()+(self.z&b.x).bit_count())&1
    def neg(self):return Pauli(self.x,self.z,(self.p+2)&3)
    def phase_on(self,b):
        return (self.p+2*((self.z&b).bit_count()&1))&3
    def hermitian(self):
        return (self.p+(self.x&self.z).bit_count())%2==0


def _reduce(v,basis):
    # basis maps leading highest bit to vector. Continue across absent pivots.
    for i,r in basis:
        if v>>i&1:v^=r
    return v


def _separator(x,keys,n):
    """Return f orthogonal to affine differences with f·x=1, or None."""
    if not x:return None
    it=iter(keys);base=next(it);d={}
    for b in it:
        v=b^base
        for i in sorted(d,reverse=True):
            if v>>i&1:v^=d[i]
        if v:
            d[v.bit_length()-1]=v
            if len(d)==n:return None
    basis=tuple(sorted(d.items(),reverse=True));res=_reduce(x,basis)
    if not res:return None
    bit=1<<(res.bit_length()-1)
    f=sum(1<<j for j in range(n) if _reduce(1<<j,basis)&bit)
    if not (f&x).bit_count()&1 or any((f&r).bit_count()&1 for _,r in basis):
        raise AssertionError('separator algebra')
    return f,((f&base).bit_count()&1)


def _dict_add(state,key,a):
    if a==_ZERO:return
    q=_add(state.get(key,_ZERO),a)
    if q==_ZERO:state.pop(key,None)
    else:state[key]=q


def _normalize(state,exp):
    if not state:return {},0
    while exp and all(all(x%2==0 for x in a) for a in state.values()):
        state={b:tuple(x//2 for x in a) for b,a in state.items()};exp-=1
    return state,exp


def _norm(state,exp):
    r=_ZERO
    for a in state.values():
        r=_add(r,_mul(_conj(a),a))
    return Cyclo(r,2*exp)


def _pauli_inner(state,exp,p):
    r=_ZERO
    for b,a in state.items():
        c=state.get(b^p.x)
        if c is not None:
            r=_add(r,_mul(_conj(c),_iphase(a,p.phase_on(b))))
    return Cyclo(r,2*exp)


CLIFFORD={'H','S','SDG','X','Y','Z','CX','CNOT','CZ','SWAP'}
GATE_ARITY={**{g:1 for g in ('H','S','SDG','X','Y','Z','T','TDG')},
            **{g:2 for g in ('CX','CNOT','CZ','SWAP')},
            'CCZ':3,'CCX':3}


class ExactFrameSimulator:
    """Structured exact Clifford+T simulator; explicit resource limits."""
    def __init__(self,n,*,max_support=65536,max_steps=4096,max_coefficient_bits=32768):
        if any(type(x) is not int for x in (n,max_support,max_steps,max_coefficient_bits)) or not 1<=n<=256 or not 1<=max_support<=1000000 or not 1<=max_steps<=100000 or not 32<=max_coefficient_bits<=131072:
            raise ValueError('exact simulation budget')
        self.n=n;self.max_support=max_support;self.max_steps=max_steps;self.max_coefficient_bits=max_coefficient_bits
        self.steps=0;self._x=[Pauli(1<<q,0) for q in range(n)];self._z=[Pauli(0,1<<q) for q in range(n)]
        self._state={0:_ONE};self._exp=0;self.peak_support=1
        self.clifford_updates=0;self.nonclifford_updates=0
        self._measurement_absorptions=0;self._measurement_projections=0

    def _clone(self):
        q=object.__new__(type(self));q.__dict__={**self.__dict__,'_x':self._x[:],'_z':self._z[:],'_state':self._state.copy()}
        return q

    @property
    def support(self):return len(self._state)

    def metrics(self):
        # This is representation size in logical records/bits, not Python RSS.
        return {'qubits':self.n,'frame_pauli_rows':2*self.n,'frame_mask_bits':4*self.n*self.n+4*self.n,
                'active_support':self.support,'peak_active_support':self.peak_support,'coefficient_integer_count':4*self.support,
                'coefficient_bits':sum(abs(v).bit_length()+1 for a in self._state.values() for v in a),'denominator_exponent':self._exp,
                'steps':self.steps,'clifford_updates':self.clifford_updates,'nonclifford_updates':self.nonclifford_updates}

    def _bind(self,state,exp):
        if len(state)>self.max_support:raise ValueError('exact support budget exceeded')
        state,exp=_normalize(state,exp)
        if exp>self.max_coefficient_bits or any(abs(x).bit_length()>self.max_coefficient_bits for a in state.values() for x in a):
            raise ValueError('exact coefficient budget exceeded')
        self._state=state;self._exp=exp;self.peak_support=max(self.support,self.peak_support)

    def _clifford(self,op,q,t=None):
        x,z=self._x,self._z
        if op=='H':x[q],z[q]=z[q],x[q]
        elif op=='S':
            a=x[q]@z[q];x[q]=Pauli(a.x,a.z,(a.p+3)&3)
        elif op=='SDG':
            a=x[q]@z[q];x[q]=Pauli(a.x,a.z,(a.p+1)&3)
        elif op=='X':z[q]=z[q].neg()
        elif op=='Z':x[q]=x[q].neg()
        elif op=='Y':x[q]=x[q].neg();z[q]=z[q].neg()
        elif op in ('CX','CNOT'):
            x[q],z[t]=x[q]@x[t],z[q]@z[t]
        elif op=='CZ':
            x[q],x[t]=x[q]@z[t],z[q]@x[t]
        elif op=='SWAP':
            x[q],x[t]=x[t],x[q];z[q],z[t]=z[t],z[q]
        else:raise ValueError('Clifford operation')
        self.clifford_updates+=1

    def inverse_pauli(self,x,z,p=None):
        if any(type(q) is not int or not 0<=q<1<<self.n for q in (x,z)):
            raise ValueError('physical Pauli mask')
        if p is None:p=(x&z).bit_count()&3
        if type(p) is not int or not 0<=p<=3:raise ValueError('physical Pauli phase')
        v=Pauli(0,0,p)
        for mask,rows in ((x,self._x),(z,self._z)):
            while mask:
                b=mask&-mask;v=v@rows[b.bit_length()-1];mask^=b
        return v

    def _pauli_sum(self,terms,extra_exp):
        # Common denominator chosen outside terms. Exact merge of aliases.
        out={}
        for p,c in terms:
            for b,a in self._state.items():
                _dict_add(out,b^p.x,_mul(c,_iphase(a,p.phase_on(b))))
            # A bounded temporary map avoids exponential memory spikes even
            # when later algebraic cancellation might reduce the final size.
            if len(out)>min(2*self.max_support,1000000):raise ValueError('temporary support budget exceeded')
        self._bind(out,self._exp+extra_exp)

    def _t(self,q,dagger):
        p=self._z[q];w=_OMEGA_DG if dagger else _OMEGA
        if not p.x:
            # Z-only action requires no support expansion or denominator.
            state={b:(_mul(w,a) if p.phase_on(b)==2 else a) for b,a in self._state.items()}
            self._bind(state,self._exp)
        else:
            self._pauli_sum(((Pauli(0,0),_add(_ONE,w)),(p,_add(_ONE,_neg(w)))),1)

    def _ccz(self,q,t,u):
        # CCZ = I - (I-Zq)(I-Zt)(I-Zu)/4.
        p,q,r=self._z[q],self._z[t],self._z[u]
        if not(p.x|q.x|r.x):
            state={b:(_neg(a) if all(x.phase_on(b)==2 for x in (p,q,r)) else a) for b,a in self._state.items()};self._bind(state,self._exp);return
        terms=[(Pauli(0,0),_scale(_ONE,4))]
        for j in range(8):
            v=Pauli(0,0)
            for i,z in enumerate((p,q,r)):
                if j>>i&1:v=v@z
            terms.append((v,_ONE if j.bit_count()&1 else _neg(_ONE)))
        self._pauli_sum(terms,2)

    def gate(self,op,*wires):
        if type(op) is not str:raise ValueError('gate name')
        op=op.upper()
        if op not in GATE_ARITY or len(wires)!=GATE_ARITY[op] or any(type(q) is not int or not 0<=q<self.n for q in wires) or len(set(wires))!=len(wires) or self.steps>=self.max_steps:
            raise ValueError('gate domain')
        if op in CLIFFORD:self._clifford(op,*wires)
        elif op in ('T','TDG'):
            self._t(wires[0],op=='TDG');self.nonclifford_updates+=1
        elif op=='CCZ':
            self._ccz(*wires);self.nonclifford_updates+=1
        else:
            # CCX = H(target) CCZ H(target). Candidate clone gives atomic
            # rollback if exact support/coefficient budget rejects the gate.
            candidate=self._clone();candidate._clifford('H',wires[2]);candidate._ccz(*wires);candidate._clifford('H',wires[2])
            self._x,self._z=candidate._x,candidate._z
            self._state,self._exp=candidate._state,candidate._exp
            self.peak_support=candidate.peak_support;self.clifford_updates=candidate.clifford_updates
            self.nonclifford_updates+=1
        self.steps+=1
        return self

    def run(self,circuit):
        for g in circuit:
            if not isinstance(g,(tuple,list)) or not g:raise ValueError('gate row')
            self.gate(*g)
        return self

    def norm_squared(self):return _norm(self._state,self._exp)

    def pauli_expectation(self,x,z,p=None):
        q=self.inverse_pauli(x,z,p)
        if not q.hermitian():raise ValueError('expectation requires Hermitian Pauli')
        return _pauli_inner(self._state,self._exp,q)

    def _measurement_rotation(self,p,sign,f,offset):
        # K = (-1)^offset Z^f stabilizes every current active coefficient;
        # P,K anticommute. A=sign P K is anti-Hermitian; U_R=(I+A)/sqrt(2)
        # gives normalized measurement on this subspace.
        k=Pauli(0,f,2*offset);a=p@k
        if sign==-1:a=a.neg()
        if not p.anticommutes(k) or a.hermitian():raise AssertionError('measurement rotation')
        def transform(v):return v@a if v.anticommutes(a) else v
        self._x=[transform(v) for v in self._x];self._z=[transform(v) for v in self._z]
        self._measurement_absorptions+=1

    def _project(self,p,sign):
        if sign not in (-1,1):raise ValueError('measurement sign')
        if not self._state:return False
        # Apply an actual unnormalized projector. The absorb case is handled
        # separately by _measure because its probability factor is 1/2.
        c=_pauli_inner(self._state,self._exp,p);n=self.norm_squared()
        if c==n*sign:return True
        if c==n*(-sign):self._state={};self._exp=0;return False
        self._pauli_sum(((Pauli(0,0),_ONE),(p,_scale(_ONE,sign))),1)
        self._measurement_projections+=1
        return bool(self._state)

    @staticmethod
    def _choose_plus(numerator,denominator,rng):
        # Exact branch boundary for a real algebraic ratio. Draw successive
        # uniform pseudorandom bits and decide when the dyadic interval lies
        # entirely to one side. No binary64 probability rounding.
        if numerator.real_sign()<0 or (denominator-numerator).real_sign()<0 or denominator.real_sign()<=0:
            raise ArithmeticError('invalid probability')
        if numerator==CZERO:return False
        if numerator==denominator:return True
        prefix=0
        for k in range(1,4097):
            prefix=(prefix<<1)|rng.getrandbits(1)
            scaled=numerator.dyadic(-k)
            if (scaled-denominator*(prefix+1)).real_sign()>=0:return True
            if (scaled-denominator*prefix).real_sign()<=0:return False
        raise RuntimeError('exact sampling bit budget exceeded')

    def _measure(self,q,sign=None,rng=None):
        p=self._z[q]
        sep=_separator(p.x,self._state,self.n) if self._state else None
        if sep is not None:
            if sign is None:sign=1 if rng.getrandbits(1)==0 else -1
            self._measurement_rotation(p,sign,*sep)
            return sign,1  # independent probability factor 1/2
        if sign is None:
            n=self.norm_squared();plus=(n+_pauli_inner(self._state,self._exp,p)).dyadic(1)
            sign=1 if self._choose_plus(plus,n,rng) else -1
        self._project(p,sign)
        return sign,0

    def _pure_basis_word(self):
        return next(iter(self._state)) if len(self._state)==1 else None

    def _affine_readout(self,word):
        # A computational-basis frame state U|word> is a stabilizer state.
        # A product of physical Z rows is a diagonal constraint iff its
        # inverse-frame X mask is zero. Track row combinations in GF(2)
        # elimination; the remaining independent combinations are constraints.
        rows={};constraints=[]
        for q,p in enumerate(self._z):
            x=p.x;comb=1<<q
            for k,(a,c) in sorted(rows.items(),reverse=True):
                if x>>k&1:x^=a;comb^=c
            if x:rows[x.bit_length()-1]=(x,comb)
            else:
                z=self.inverse_pauli(0,comb)
                if z.x or z.phase_on(word)%2:raise AssertionError('stabilizer readout phase')
                constraints.append((comb,z.phase_on(word)//2))
        # RREF of parity constraints, choosing low pivot bits. Free
        # coordinates parameterize the exact affine support uniformly.
        pvt={}
        for mask,b in constraints:
            for k,(r,t) in sorted(pvt.items()):
                if mask>>k&1:mask^=r;b^=t
            if not mask:
                if b:raise AssertionError('inconsistent readout')
                continue
            pivot=(mask&-mask).bit_length()-1
            for k,(r,t) in list(pvt.items()):
                if r>>pivot&1:pvt[k]=(r^mask,t^b)
            pvt[pivot]=(mask,b)
        base=sum(b<<q for q,(_,b) in pvt.items())
        basis=[]
        for j in range(self.n):
            if j not in pvt:
                basis.append((1<<j)^sum(((r>>j)&1)<<q for q,(r,_) in pvt.items()))
        if len(basis)!=len(rows):raise AssertionError('affine support rank')
        return base,tuple(basis),tuple(pvt.values())

    def _pure_probability(self,index):
        word=self._pure_basis_word()
        if word is None:return None
        base,basis,constraints=self._affine_readout(word)
        if any((r&index).bit_count()%2!=b for r,b in constraints):return CZERO
        return Cyclo(_ONE,len(basis))

    def _pure_samples(self,count,rng):
        word=self._pure_basis_word()
        if word is None:return None
        base,basis,_=self._affine_readout(word);out=[]
        for _ in range(count):
            coeff=rng.getrandbits(len(basis));v=base
            while coeff:
                b=coeff&-coeff;v^=basis[b.bit_length()-1];coeff^=b
            out.append(v)
        return out

    def basis_probability(self,index):
        if type(index) is not int or not 0<=index<1<<self.n:raise ValueError('basis index')
        p=self._pure_probability(index)
        if p is not None:return p
        work=self._clone();halves=0
        for q in range(self.n):
            if not work._state:return CZERO
            _,n=work._measure(q,-1 if index>>q&1 else 1);halves+=n
        return work.norm_squared().dyadic(halves)

    def sample_z(self,count,*,seed=0):
        if type(count) is not int or not 1<=count<=10000 or type(seed) is not int or seed<0:
            raise ValueError('sampling domain')
        rng=Random(seed);out=[]
        pure=self._pure_samples(count,rng)
        if pure is not None:return pure
        for _ in range(count):
            work=self._clone();word=0
            for q in range(self.n):
                sign,_=work._measure(q,rng=rng)
                if sign==-1:word|=1<<q
                if not work._state:raise AssertionError('sampled zero-probability path')
            out.append(word)
        return out


class FactoredFrameSimulator(ExactFrameSimulator):
    """Exact adaptive sparse tensor-product frame, joining only needed factors.

    Factors live on disjoint frame-coordinate bit masks, not physical qubits
    after the Clifford frame. A Pauli sum merges factors only when its local
    action is not a known eigenvalue on the initial product state. Each Pauli
    term is reduced separately against omitted eigenfactors, so noncommuting
    local factors are never incorrectly moved across an intermediate operator.
    Product structure is retained; no numerical low-rank truncation. This
    implementation does not attempt to split newly entangled factors.
    """
    def __init__(self,n,*,max_support=65536,max_steps=4096,max_coefficient_bits=32768,max_total_support=None):
        super().__init__(n,max_support=max_support,max_steps=max_steps,max_coefficient_bits=max_coefficient_bits)
        if max_total_support is None:max_total_support=max(n,max_support)
        if type(max_total_support) is not int or not n<=max_total_support<=1000000:
            raise ValueError('factor aggregate budget')
        self.max_total_support=max_total_support
        del self._state,self._exp
        self._factors={1<<q:({0:_ONE},0) for q in range(n)}
        self.peak_support=n;self.peak_factor_support=1
        self.merges=0;self._zero=False

    def _clone(self):
        # Factor dictionaries are immutable by convention: every mutation
        # constructs and replaces a complete factor/partition first.
        q=object.__new__(type(self));q.__dict__={**self.__dict__,'_x':self._x[:],'_z':self._z[:],'_factors':self._factors.copy()}
        return q

    @property
    def support(self):return sum(len(a) for a,_ in self._factors.values()) if not self._zero else 0

    def metrics(self):
        sizes=[len(a) for a,_ in self._factors.values()] if not self._zero else []
        cartesian=1
        for s in sizes:cartesian*=s
        return {'qubits':self.n,'frame_pauli_rows':2*self.n,'frame_mask_bits':4*self.n*self.n+4*self.n,
                'active_support':self.support,'peak_active_support':self.peak_support,
                'factor_count':len(sizes),'max_factor_support':max(sizes,default=0),'peak_factor_support':self.peak_factor_support,
                'cartesian_frame_support':cartesian if not self._zero else 0,'factor_merges':self.merges,
                'coefficient_integer_count':4*self.support,'coefficient_bits':sum(abs(v).bit_length()+1 for a,_ in self._factors.values() for c in a.values() for v in c),
                'denominator_exponent_max':max((e for _,e in self._factors.values()),default=0),
                'steps':self.steps,'clifford_updates':self.clifford_updates,'nonclifford_updates':self.nonclifford_updates}

    def _pure_basis_word(self):
        if self._zero or any(len(a)!=1 for a,_ in self._factors.values()):return None
        return sum(next(iter(a)) for a,_ in self._factors.values())

    def norm_squared(self):
        if self._zero:return CZERO
        n=CONE
        for state,e in self._factors.values():n=n*_norm(state,e)
        return n

    def _expectation(self,p):
        if self._zero:return CZERO
        val=CONE;phase=p.p
        for m,(state,e) in self._factors.items():
            x,z=p.x&m,p.z&m
            if x|z:
                k=(x&z).bit_count()&3
                val=val*_pauli_inner(state,e,Pauli(x,z,k));phase-=k
            else:val=val*_norm(state,e)
            if val==CZERO:return CZERO
        return Cyclo(_iphase(val.coeffs,phase),val.exp)

    def pauli_expectation(self,x,z,p=None):
        q=self.inverse_pauli(x,z,p)
        if not q.hermitian():raise ValueError('expectation requires Hermitian Pauli')
        return self._expectation(q)

    def _pauli_sum(self,terms,extra_exp):
        if self._zero:return
        terms=tuple(terms)
        # Determine omitted factors which are eigenstates of every whole
        # Pauli term, including products. Identity terms omit without work.
        join=set();eigen={}
        for mask,(state,e) in self._factors.items():
            norm=None
            for p,c in terms:
                x,z=p.x&mask,p.z&mask
                if not x|z:continue
                key=(mask,x,z)
                if key not in eigen:
                    if norm is None:norm=_norm(state,e)
                    v=_pauli_inner(state,e,Pauli(x,z,(x&z).bit_count()&3))
                    eigen[key]=1 if v==norm else -1 if v==-norm else 0
                if eigen[key]==0:join.add(mask)
        if not join:
            # Scalar operation; use one factor to retain exact relative
            # branch weights (global phase itself is unobservable).
            join.add(next(iter(self._factors)))
        merged=0;state={0:_ONE};e=0
        untouched=sum(len(a) for m,(a,_) in self._factors.items() if m not in join)
        for mask in sorted(join):
            a,d=self._factors[mask];size=len(state)*len(a)
            if size>self.max_support or size+untouched>self.max_total_support or e+d>self.max_coefficient_bits:raise ValueError('factor merge support budget exceeded')
            state={b^c:_mul(x,y) for b,x in state.items() for c,y in a.items()}
            e+=d;merged|=mask
        reduced=[]
        for p,c in terms:
            phase=p.p
            for mask in self._factors:
                if mask in join:continue
                x,z=p.x&mask,p.z&mask
                if x|z:
                    sign=eigen[(mask,x,z)]
                    if not sign:raise AssertionError('non-eigen factor omitted')
                    phase-=(x&z).bit_count()&3
                    if sign<0:phase+=2
            reduced.append((Pauli(p.x&merged,p.z&merged,phase&3),c))
        out={}
        for p,c in reduced:
            for b,a in state.items():
                _dict_add(out,b^p.x,_mul(c,_iphase(a,p.phase_on(b))))
            if len(out)>min(2*self.max_support,1000000):raise ValueError('temporary factor support budget exceeded')
        out,e=_normalize(out,e+extra_exp)
        if not out:
            self._zero=True;return
        if len(out)>self.max_support or e>self.max_coefficient_bits or any(abs(x).bit_length()>self.max_coefficient_bits for a in out.values() for x in a):
            raise ValueError('factor resource budget exceeded')
        new={m:a for m,a in self._factors.items() if m not in join};new[merged]=(out,e)
        total=sum(len(a) for a,_ in new.values())
        if total>self.max_total_support:raise ValueError('factor aggregate budget exceeded')
        self._factors=new;self.peak_support=max(total,self.peak_support);self.peak_factor_support=max(len(out),self.peak_factor_support)
        if len(join)>1:self.merges+=1

    def _t(self,q,dagger):
        p=self._z[q];w=_OMEGA_DG if dagger else _OMEGA
        self._pauli_sum(((Pauli(0,0),_add(_ONE,w)),(p,_add(_ONE,_neg(w)))),1)

    def _ccz(self,q,t,u):
        p,q,r=self._z[q],self._z[t],self._z[u]
        terms=[(Pauli(0,0),_scale(_ONE,4))]
        for j in range(8):
            v=Pauli(0,0)
            for i,z in enumerate((p,q,r)):
                if j>>i&1:v=v@z
            terms.append((v,_ONE if j.bit_count()&1 else _neg(_ONE)))
        self._pauli_sum(terms,2)

    def gate(self,op,*wires):
        if type(op) is not str:raise ValueError('gate name')
        if op.upper()!='CCX':return super().gate(op,*wires)
        if len(wires)!=3 or any(type(q) is not int or not 0<=q<self.n for q in wires) or len(set(wires))!=3 or self.steps>=self.max_steps:
            raise ValueError('gate domain')
        candidate=self._clone();candidate._clifford('H',wires[2]);candidate._ccz(*wires);candidate._clifford('H',wires[2])
        self.__dict__=candidate.__dict__;self.steps+=1;self.nonclifford_updates+=1
        return self

    def _measure(self,q,sign=None,rng=None):
        p=self._z[q]
        sep=None
        if not self._zero and p.x:
            # A translation outside any local affine span is outside the
            # product span; absorb the resulting exact measurement rotation.
            for mask,(state,_) in self._factors.items():
                if p.x&mask:
                    local=_separator(p.x&mask,state,self.n)
                    if local is not None:
                        # Restrict the separator to this factor if free
                        # coordinates outside the factor were chosen.
                        f,offset=local;sep=(f&mask,offset);break
        if sep is not None:
            if sign is None:sign=1 if rng.getrandbits(1)==0 else -1
            self._measurement_rotation(p,sign,*sep)
            return sign,1
        n=self.norm_squared();v=self._expectation(p)
        if sign is None:
            sign=1 if self._choose_plus((n+v).dyadic(1),n,rng) else -1
        if v==n*sign:return sign,0
        if v==n*(-sign):
            self._zero=True;return sign,0
        self._pauli_sum(((Pauli(0,0),_ONE),(p,_scale(_ONE,sign))),1)
        self._measurement_projections+=1
        return sign,0

    def _independent_readout(self):
        # If all singleton frame factors are measured through disjoint
        # singleton inverse-Z images (permutation allowed), the physical
        # computational output is a product distribution. Precompute exact
        # local probabilities once, not once per measurement and shot.
        if self._zero or len(self._factors)!=self.n:return None
        seen=set();rows=[]
        for p in self._z:
            mask=p.x|p.z
            if mask.bit_count()!=1 or mask in seen or mask not in self._factors:return None
            seen.add(mask);state,e=self._factors[mask];n=_norm(state,e)
            plus=(n+_pauli_inner(state,e,p)).dyadic(1)
            rows.append((plus,n))
        return rows

    def basis_probability(self,index):
        if type(index) is not int or not 0<=index<1<<self.n:raise ValueError('basis index')
        p=self._pure_probability(index)
        if p is not None:return p
        rows=self._independent_readout()
        if rows is not None:
            v=CONE
            for q,(plus,norm) in enumerate(rows):v=v*(norm-plus if index>>q&1 else plus)
            return v
        work=self._clone();halves=0
        for q in range(self.n):
            if work._zero:return CZERO
            _,n=work._measure(q,-1 if index>>q&1 else 1);halves+=n
        return work.norm_squared().dyadic(halves)

    def sample_z(self,count,*,seed=0):
        if type(count) is not int or not 1<=count<=10000 or type(seed) is not int or seed<0:
            raise ValueError('sampling domain')
        rng=Random(seed);out=[]
        pure=self._pure_samples(count,rng)
        if pure is not None:return pure
        rows=self._independent_readout()
        if rows is not None:
            fair=[];fixed=0;biased=[]
            for q,(plus,norm) in enumerate(rows):
                if plus==CZERO:fixed|=1<<q
                elif plus==norm:continue
                elif plus*2==norm:fair.append(q)
                else:biased.append((q,plus,norm))
            if len(fair)==self.n:
                return [rng.getrandbits(self.n) for _ in range(count)]
            out=[]
            for _ in range(count):
                word=fixed;bits=rng.getrandbits(len(fair))
                for i,q in enumerate(fair):word|=((bits>>i)&1)<<q
                for q,plus,norm in biased:
                    if not self._choose_plus(plus,norm,rng):word|=1<<q
                out.append(word)
            return out
        for _ in range(count):
            work=self._clone();word=0
            for q in range(self.n):
                sign,_=work._measure(q,rng=rng)
                if sign==-1:word|=1<<q
                if work._zero:raise AssertionError('sampled zero-probability path')
            out.append(word)
        return out


def _parse_mask(value):
    if type(value) is int:return value
    if type(value) is str and value.startswith('0x') and 2<len(value)<=66:
        return int(value,16)
    raise ValueError('basis/Pauli mask must be integer or 0x hex')


def _pauli_query(query,n):
    if isinstance(query,dict):
        if set(query)-{'x','z','p'}:raise ValueError('Pauli fields')
        return _parse_mask(query.get('x',0)),_parse_mask(query.get('z',0)),query.get('p')
    if not isinstance(query,list):raise ValueError('Pauli query')
    x=z=0;seen=set()
    for entry in query:
        if not isinstance(entry,list) or len(entry)!=2:raise ValueError('Pauli site row')
        q,op=entry
        if type(q) is not int or not 0<=q<n or q in seen or op not in ('I','X','Y','Z'):raise ValueError('Pauli site')
        seen.add(q)
        if op in ('X','Y'):x|=1<<q
        if op in ('Z','Y'):z|=1<<q
    return x,z,None


def simulate_json(spec,*,backend=None):
    """Public bounded JSON circuit/observable interface.

    Results are exact dyadic eighth-root coefficients. Amplitudes are not
    exposed: the Clifford tableau represents projective global phase only.
    A resource-limit exception returns no silent approximate fallback.
    """
    if not isinstance(spec,dict):raise ValueError('circuit document')
    if set(spec)-{'n','circuit','gates','queries','backend','limits'}:raise ValueError('unknown circuit document field')
    n=spec['n'];gates=spec.get('circuit',spec.get('gates'))
    if 'circuit' in spec and 'gates' in spec and spec['circuit']!=spec['gates']:raise ValueError('conflicting circuit lists')
    if not isinstance(gates,list) or len(gates)>100000:raise ValueError('circuit list')
    if backend is None:backend=spec.get('backend','factored')
    classes={'frame':ExactFrameSimulator,'factored':FactoredFrameSimulator}
    if backend not in classes:raise ValueError('backend')
    limits=spec.get('limits',{})
    valid={'max_support','max_steps','max_coefficient_bits'}|({'max_total_support'} if backend=='factored' else set())
    if not isinstance(limits,dict) or set(limits)-valid:raise ValueError('resource fields')
    s=classes[backend](n,**limits)
    for gate in gates:
        if not isinstance(gate,list) or not gate:raise ValueError('gate row')
        if gate[0]=='RZ8':
            if len(gate)!=3 or type(gate[2]) is not int or not -4096<=gate[2]<=4096:raise ValueError('RZ8 phase')
            # P(k*pi/4) is equivalent to RZ up to unreported global phase.
            q=gate[1];k=gate[2]%8
            if type(q) is not int or not 0<=q<n:raise ValueError('RZ8 wire')
            if k>4:
                for _ in range(8-k):s.gate('TDG',q)
            else:
                for _ in range(k):s.gate('T',q)
        else:s.gate(*gate)
    queries=spec.get('queries',{})
    if not isinstance(queries,dict) or set(queries)-{'basis_probabilities','paulis','samples','seed'}:raise ValueError('unknown query fields')
    prob=queries.get('basis_probabilities',[]);pauli=queries.get('paulis',[])
    if not isinstance(prob,list) or len(prob)>4096 or not isinstance(pauli,list) or len(pauli)>4096:raise ValueError('query budget')
    result={'schema':'axiom.vqc.exact-frame/v1','backend':backend,'n':n,'semantics':'exact projective state observables; absolute amplitudes/global phase not exposed',
            'norm_squared':s.norm_squared().json(),'metrics':s.metrics(),
            'basis_probabilities':[],'pauli_expectations':[]}
    for v in prob:
        i=_parse_mask(v);result['basis_probabilities'].append({'index':i,'value':s.basis_probability(i).json()})
    for q in pauli:
        x,z,p=_pauli_query(q,n)
        result['pauli_expectations'].append({'x':x,'z':z,'p':(x&z).bit_count()&3 if p is None else p,
                                             'value':s.pauli_expectation(x,z,p).json()})
    if 'samples' in queries:
        result['samples']=s.sample_z(queries['samples'],seed=queries.get('seed',0))
        result['sampling_semantics']='seeded pseudorandom draws; exact algebraic probability boundaries, finite frequency is statistical'
    return result


def main():
    import argparse
    import json
    from pathlib import Path
    p=argparse.ArgumentParser(description='Bounded exact Clifford+T frame simulator')
    p.add_argument('input',type=Path);p.add_argument('--backend',choices=['frame','factored']);p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.input.stat().st_size>16_000_000:p.error('input byte budget')
    try:
        spec=json.loads(args.input.read_text());result=simulate_json(spec,backend=args.backend)
    except (ValueError,TypeError,KeyError,ArithmeticError,RuntimeError) as e:
        p.exit(2,f'Rejected exact simulation: {e}\n')
    payload=json.dumps(result,indent=2)+'\n'
    if args.output is None:print(payload,end='')
    else:args.output.write_text(payload)


if __name__=='__main__':main()
