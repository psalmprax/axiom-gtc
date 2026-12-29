"""Polar CSS code-compiled phase-and-permutation simulator, fixed |+> input.

Uses the parity-syndrome tensor train with implicit sparse cores, plus exact
cyclotomic contraction. No universal-circuit or fault-tolerance claim.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from .exact_frame_simulator import Cyclo


def _bits(x):
    while x:
        m=x&-x; yield m.bit_length()-1; x^=m


def parity(x): return x.bit_count() & 1


def _xor(values):
    a=0
    for v in values:a^=v
    return a


def _subset_row(u):
    ans=0; j=u
    while True:
        ans |= 1<<j
        if not j:return ans
        j=(j-1)&u


@lru_cache(maxsize=10)
def _butterfly_masks(level):
    n=1<<level
    return tuple((b,sum(1<<j for j in range(n) if j&b)) for b in (1<<i for i in range(level)))


def _polar_transform(v,level,up=False):
    """Bit-packed row/column F^tensor(level) (an involution)."""
    allbits=(1<<(1<<level))-1
    for b,high in _butterfly_masks(level):
        if up:v ^= (v & (allbits^high))<<b
        else:v ^= (v & high)>>b
    return v


@dataclass(frozen=True)
class PolarCSS:
    level:int
    def __post_init__(self):
        if type(self.level) is not int or not 2<=self.level<=10:raise ValueError('level 2..10')
    @property
    def n(self):return 1<<self.level
    @cached_property
    def logical_rows(self):return tuple(u for u in range(self.n) if u.bit_count()>=2)
    @property
    def k(self):return self.n-self.level-1
    def syndrome(self,physical):
        if not 0<=physical<1<<self.n:raise ValueError('physical mask')
        return _xor(_bits(physical))
    def encode(self,logical):
        if not 0<=logical<1<<self.k:raise ValueError('logical mask')
        rows=self.logical_rows
        return _polar_transform(sum(1<<rows[i] for i in _bits(logical)),self.level)
    def decode(self,physical):
        if self.syndrome(physical):raise ValueError('not in code support')
        v=_polar_transform(physical,self.level)
        return sum(((v>>u)&1)<<i for i,u in enumerate(self.logical_rows))
    def logical_z(self,i):
        if not 0<=i<self.k:raise ValueError('logical wire')
        u=self.logical_rows[i]
        return sum(1<<j for j in range(self.n) if j&u==u)
    def pauli(self,x,z):
        if not 0<=z<1<<self.k:raise ValueError('logical Z mask')
        a=self.encode(x);rows=self.logical_rows
        b=_polar_transform(sum(1<<rows[i] for i in _bits(z)),self.level,up=True)
        return a,b
    def phase_mask(self,j):
        if not 0<j<self.n:raise ValueError('X-check site cannot be phased')
        return sum(1<<i for i,u in enumerate(self.logical_rows) if j&u==j)
    def linear_permutation(self,columns):
        cols=tuple(columns)
        if len(cols)!=self.level or any(type(c) is not int or not 0<=c<self.n for c in cols):raise ValueError('linear columns')
        p=tuple(_xor(cols[i] for i in _bits(j)) for j in range(self.n))
        if len(set(p))!=self.n:raise ValueError('singular automorphism')
        return p
    def validate_permutation(self,p):
        p=tuple(p)
        if len(p)!=self.n or self.linear_permutation(tuple(p[1<<i] for i in range(self.level)))!=p:
            raise ValueError('only invertible binary linear coordinate maps admitted')
        return p
    def logical_permutation(self,p):
        p=self.validate_permutation(p)
        return tuple(self.decode(sum(1<<p[j] for j in _bits(_subset_row(u)))) for u in self.logical_rows)


class CodeCompiledPhase:
    """Physical phases stored by tensor-site; logical wire relabeling is lazy.

    Encoded |+> input is uniform on XOR-syndrome-zero bitstrings. The sparse
    tensor transitions are s -> s xor j*b; phases are onsite and relabeling
    moves coordinates, never physically swaps the tensor cores.
    """
    def __init__(self,code):
        self.code=code;self.sites=list(range(code.n));self.phase=[0]*code.n
    def permute(self,p):
        p=self.code.validate_permutation(p)
        self.sites=[p[j] for j in self.sites]
    def diagonal(self,exponents):
        e=tuple(exponents)
        if len(e)!=self.code.n or any(type(x) is not int for x in e) or e[0]%8:
            raise ValueError('integer pi/4 phases, no rotation on X-check site')
        self.phase=[(a+e[j])%8 for a,j in zip(self.phase,self.sites)]
    def physical_exponents(self):
        a=[0]*self.code.n
        for j,e in zip(self.sites,self.phase):a[j]=e
        return tuple(a)
    def logical_phase_terms(self):
        return tuple((self.code.phase_mask(j),e) for j,e in enumerate(self.physical_exponents()) if j and e)
    def expectation_dp(self,x,z):
        a,b=self.code.pauli(x,z)
        # P=i^|x&z| X^a Z^b, no phase on the encoded |+> ancilla.
        # In a site basis b_local contributes (-1)^b; conjugated phase
        # contributes omega^{e*(bit - (bit xor a))}.
        n=self.code.n; dp=[[0]*8 for _ in range(n)];dp[0][0]=1
        for site,(j,e) in enumerate(zip(self.sites,self.phase)):
            af=(a>>j)&1;bf=(b>>j)&1
            base=-e*af; delta=2*e*af+4*bf
            # base tracked separately to avoid per-row duplicate shifts.
            if site==0: offset=0
            offset += base
            nxt=[row.copy() for row in dp]
            for s,row in enumerate(dp):
                dst=nxt[s^j]
                for r,c in enumerate(row):
                    if c:dst[(r+delta)&7]+=c
            dp=nxt
        shift=(offset+2*(x&z).bit_count())&7
        coeff=[0]*4
        for r,v in enumerate(dp[0]):
            r=(r+shift)&7;coeff[r&3]+=v if r<4 else -v
        return Cyclo(tuple(coeff),n-self.code.level)
    def expectation(self,x,z):
        """Dual syndrome contraction; exact roots-of-unity factor products.

        Use delta=0 or 4 sites as hard parity filters on the bond dual index.
        Surviving factors are grouped by their eight exponents, then powered
        by squaring. This algebraic contraction avoids materializing cores.
        """
        a,b=self.code.pauli(x,z);n=self.code.n
        sites=[]; offset=2*(x&z).bit_count(); survivors=list(range(n))
        for j,e in zip(self.sites,self.phase):
            af=(a>>j)&1;bf=(b>>j)&1
            offset-=e*af;d=(2*e*af+4*bf)&7
            if d in (0,4):
                survivors=[t for t in survivors if parity(t&j)==d//4]
                if not survivors:return Cyclo((0,0,0,0))
            sites.append((j,d))
        def root(r):
            r &= 7;c=[0]*4;c[r&3]=1 if r<4 else -1
            return Cyclo(tuple(c))
        one=Cyclo((1,0,0,0));total=Cyclo((0,0,0,0))
        factors=[one+root(r) for r in range(8)]
        powers={}
        def power(r,c):
            key=(r,c)
            if key not in powers:
                value=one;f=factors[r];m=c
                while m:
                    if m&1:value=value*f
                    m>>=1
                    if m:f=f*f
                powers[key]=value
            return powers[key]
        for t in survivors:
            counts=[0]*8
            for j,d in sites:counts[(d+4*parity(t&j))&7]+=1
            v=one
            for r,c in enumerate(counts):
                if c:v=v*power(r,c)
            total=total+v
        return (total*root(offset)).dyadic(n)

    @property
    def bond_cap(self):return self.code.n
    @property
    def implicit_tensor_parameters(self):return 2*self.code.n
