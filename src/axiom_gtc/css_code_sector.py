"""Opt-in single-logical CSS affine sector, with exact Pauli masks and bounded output.

Indices use the site-zero LSB convention of SparseQuantum, not MPS.statevector.
Complex logical values are numerical; binary syndrome and frame algebra are exact.
"""
from dataclasses import dataclass, field
from itertools import combinations
import math
from types import MappingProxyType
import numpy as np
from .sparse_quantum import SparseQuantum

SPARSE_CAP = 1_000_000
SOURCE_CYCLIC_COMMIT = 'b26f364fdae2279a83d8b19e87948097464aaeb1'
SOURCE_CYCLIC_RECEIPT_SHA256 = '398a323b6ac9404e6af70692c8f6fa3b2f37417261d0157cbe19c57aadb684e4'
SOURCE_CYCLIC_PROGRAM_SHA256 = '414e811d6170bc038bf488acc4989215c8251b1144cb991f6cff9614792073bb'
CYCLIC64_X = (19019971411729, 38039942823458, 76079885646916, 152159771293832, 287567464910337, 575134929820674, 1134036668024597, 2268073336049194, 4517711240078149, 9016988927064475, 18014960164686887, 36029920329373774, 72059840658747548, 144119681317495096, 288239362634990192, 576461941051636721, 1152923882103273442, 2305847764206546884, 4611695528413093768)
CYCLIC64_Z = (17392595, 34785190, 69570380, 139140760, 278281520, 539302323, 1078604646, 2157209292, 4297174603, 8594349206, 17188698412, 34360005003, 68720010006, 137440020012, 274880040024, 549760080048, 1099520160096, 2199024107795, 4398048215590, 8796096431180, 17592192862360, 35184385724720, 70368755270067, 140737494376629, 281474988753258, 562949960163591, 1125899920327182, 2251799823312847, 4503599630298189, 9007199260596378, 18014398521192756, 36028797026042299, 72057594052084598, 144115188088005951, 288230376159816109, 576460752319632218, 1152921504622036327, 2305843009226729757, 4611686018436084201, 558929, 1117858, 6694860, 11167828, 9223372036854775808)
CYCLIC64_LX, CYCLIC64_LZ = 3031245406183, 2235716


def parity(a, b):
    return (a & b).bit_count() & 1


def rank(rows):
    pivots = {}
    for value in rows:
        while value:
            h = value.bit_length()-1
            if h not in pivots:
                pivots[h] = value
                break
            value ^= pivots[h]
    return len(pivots)


def columns(rows, n):
    return tuple(sum(((r >> q) & 1) << i for i, r in enumerate(rows)) for q in range(n))


def signature(mask, cols):
    value = 0
    while mask:
        bit = mask & -mask
        value ^= cols[bit.bit_length()-1]
        mask ^= bit
    return value


def byte_tables(cols):
    out=[]
    for i in range(0,len(cols),8):
        table=[0]
        for c in cols[i:i+8]:table += [x^c for x in table]
        out.append(tuple(table))
    return tuple(out)


def dense_signature(mask,tables):
    value=0
    for table in tables:
        value ^= table[mask&255]
        mask >>= 8
    return value


@dataclass(frozen=True)
class CSSCode:
    n: int
    sx: tuple
    sz: tuple
    lx: int
    lz: int
    _xcols: tuple = field(init=False, repr=False)
    _zcols: tuple = field(init=False, repr=False)
    _amplitude_scale: float = field(init=False, repr=False)
    _xtables: tuple = field(init=False, repr=False, compare=False)
    _ztables: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.n) is not int or not 1 <= self.n <= 64:
            raise ValueError('CSS width')
        sx, sz = tuple(self.sx), tuple(self.sz)
        for value in (*sx, *sz, self.lx, self.lz):
            if type(value) is not int or not 0 < value < 1 << self.n:
                raise ValueError('CSS check/witness range')
        if len(sx)+len(sz) != self.n-1 or rank(sx)!=len(sx) or rank(sz)!=len(sz):
            raise ValueError('CSS must have independent checks and one logical qubit')
        if any(parity(x,z) for x in sx for z in sz):
            raise ValueError('noncommuting CSS checks')
        if any(parity(self.lx,z) for z in sz) or any(parity(self.lz,x) for x in sx) or not parity(self.lx,self.lz):
            raise ValueError('invalid logical pairing')
        object.__setattr__(self,'sx',sx);object.__setattr__(self,'sz',sz)
        object.__setattr__(self,'_xcols',columns(sz,self.n))
        object.__setattr__(self,'_zcols',columns(sx,self.n))
        object.__setattr__(self,'_amplitude_scale',2.**(-len(sx)/2))
        object.__setattr__(self,'_xtables',byte_tables(self._xcols))
        object.__setattr__(self,'_ztables',byte_tables(self._zcols))

    @classmethod
    def cyclic64(cls):
        return cls(64,CYCLIC64_X,CYCLIC64_Z,CYCLIC64_LX,CYCLIC64_LZ)

    def mask(self, value):
        if type(value) is not int or not 0 <= value < 1 << self.n:
            raise ValueError('Pauli/index range')

    @property
    def basis_support(self):
        return 1 << len(self.sx)

    def syndrome(self,x,z):
        self.mask(x);self.mask(z)
        return ((signature(x,self._xcols) if x.bit_count()<8 else dense_signature(x,self._xtables)),
                (signature(z,self._zcols) if z.bit_count()<8 else dense_signature(z,self._ztables)))

    def branch(self,index):
        """Membership in dual-Z support by exact parity; logical-Z picks coset."""
        self.mask(index)
        # Dense typical support words: packed columns or early parity exits.
        if (self.sz and parity(index,self.sz[0])) or dense_signature(index,self._xtables):
            return None
        return parity(index,self.lz)

    def support_words(self, branch, *, max_support=SPARSE_CAP):
        if type(branch) is not int or branch not in (0,1) or type(max_support) is not int or not 1 <= max_support <= SPARSE_CAP or self.basis_support > max_support:
            raise ValueError('sparse branch budget/domain')
        words=[self.lx if branch else 0]
        for x in self.sx:
            words += [i^x for i in words]
        return words


@dataclass(frozen=True)
class LowWeightCSSDecoder:
    """Bounded minimum-weight syndrome table. No guarantee outside radius.

    Equal syndromes with different logical cosets are marked ambiguous, rather
    than silently choosing a logical correction. Degenerate stabilizer-equivalent
    patterns keep the first representative. Missing/ambiguous means abstention.
    """
    code: CSSCode
    radius: int = 3
    max_patterns: int = 100_000
    _xt: object = field(init=False,repr=False)
    _zt: object = field(init=False,repr=False)

    def __post_init__(self):
        if not isinstance(self.code,CSSCode) or type(self.radius) is not int or not 0<=self.radius<=3 or type(self.max_patterns) is not int or not 1<=self.max_patterns<=100_000:
            raise ValueError('decoder budget')
        if sum(math.comb(self.code.n,w) for w in range(self.radius+1)) > self.max_patterns:
            raise ValueError('decoder pattern budget')
        def make(cols,witness):
            table={}
            for w in range(self.radius+1):
                for pos in combinations(range(self.code.n),w):
                    syn=mask=0
                    for q in pos:
                        syn ^= cols[q];mask |= 1<<q
                    if syn not in table:table[syn]=mask
                    elif table[syn] is not None and parity(table[syn]^mask,witness):table[syn]=None
            return MappingProxyType(table)
        object.__setattr__(self,'_xt',make(self.code._xcols,self.code.lz))
        object.__setattr__(self,'_zt',make(self.code._zcols,self.code.lx))

    @property
    def table_sizes(self):
        return len(self._xt),len(self._zt)

    def representative(self,syn):
        if not isinstance(syn,tuple) or len(syn)!=2 or any(type(v) is not int or v<0 for v in syn) or syn[0]>=1<<len(self.code.sz) or syn[1]>=1<<len(self.code.sx):
            raise ValueError('syndrome range')
        x,z=self._xt.get(syn[0]),self._zt.get(syn[1])
        return None if x is None or z is None else (x,z)


class CSSCodeSector:
    """Numerical logical amplitude pair with exact signed Pauli sector."""
    def __init__(self,code,state=(1,0)):
        if not isinstance(code,CSSCode):raise ValueError('CSS code required')
        a=np.array(state,dtype=np.complex128)
        if a.shape!=(2,) or not np.isfinite(a).all() or abs(float(np.vdot(a,a).real)-1)>1e-12:
            raise ValueError('normalized logical state required')
        self.code=code;self.state=a;self.x=self.z=0;self.sign=1

    def pauli(self,x=0,z=0):
        self.code.mask(x);self.code.mask(z)
        if parity(z,self.x):self.sign=-self.sign
        self.x ^= x; self.z ^= z
        return self

    def syndrome(self):
        return self.code.syndrome(self.x,self.z)

    def canonicalize(self):
        if self.syndrome()!=(0,0):raise ValueError('pending nonzero syndrome')
        if parity(self.z,self.code.lx):self.state[1]*=-1
        if parity(self.x,self.code.lz):self.state=self.state[::-1].copy()
        self.state*=self.sign;self.x=self.z=0;self.sign=1
        return self

    def correct(self,decoder):
        """Return measured syndrome, or None without changing state if abstaining."""
        if not isinstance(decoder,LowWeightCSSDecoder) or decoder.code!=self.code:raise ValueError('decoder code mismatch')
        syn=self.syndrome();rep=decoder.representative(syn)
        if rep is None:return None
        self.pauli(*rep).canonicalize()
        return syn

    def logical(self,u):
        u=np.asarray(u,dtype=complex)
        if u.shape!=(2,2) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(2),rtol=0,atol=1e-12):raise ValueError('logical unitary required')
        self.canonicalize();self.state=u@self.state
        return self

    @property
    def support(self):
        return self.code.basis_support * int(np.count_nonzero(self.state))

    def amplitude(self,index):
        self.code.mask(index);word=index^self.x;branch=self.code.branch(word)
        if branch is None:return 0j
        return complex(self.sign*(-1 if parity(word,self.z) else 1)*self.state[branch]*self.code._amplitude_scale)

    def materialize(self,*,max_support=SPARSE_CAP):
        """Numeric amplitude dictionary within existing sparse-support ceiling."""
        if type(max_support) is not int or not 1<=max_support<=SPARSE_CAP or self.support>max_support:raise ValueError('combined sparse support budget')
        out={}
        for branch in (0,1):
            if self.state[branch]!=0:
                a=self.sign*self.state[branch]*self.code._amplitude_scale
                for word in self.code.support_words(branch,max_support=max_support):
                    out[word^self.x]=complex(-a if parity(word,self.z) else a)
        return out

    def materialize_sparse_basis(self,branch,*,max_support=SPARSE_CAP):
        """Exact Gaussian-integer SparseQuantum output of ONE framed basis branch.

        The logical coefficient is deliberately excluded. This is not a combined
        arbitrary-state representation and not a physically compiled encoder.
        """
        words=self.code.support_words(branch,max_support=max_support)
        out=SparseQuantum(self.code.n,max_support=max_support,max_steps=4096)
        out._state={v^self.x:(self.sign*(-1 if parity(v,self.z) else 1),0) for v in words}
        out.h=len(self.code.sx)
        return out
