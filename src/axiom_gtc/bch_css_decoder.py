"""Opt-in syndrome-only bounded-distance BCH decoder for 63+1 CSS sectors.

Consecutive GF(64) roots must be independently expressible in the supplied
measured checks. This is ideal binary data-error decoding, not noisy syndrome
extraction or a guarantee for errors outside the certified radius.
"""
from dataclasses import dataclass,field
from itertools import combinations
from types import MappingProxyType
from .css_code_sector import parity,byte_tables,dense_signature
from .multi_css_sector import MultiCSSCode,MultiCSSSector

FIELD_POLYNOMIAL=0x43  # x^6+x+1, the selected cyclic construction's polynomial.
ACTIVE=63
SPECTATOR=1<<63


def _mul_poly(a,b):
    out=0
    while b:
        if b&1:out^=a
        b>>=1;a<<=1
        if a&64:a^=FIELD_POLYNOMIAL
    return out


def _field():
    pow_=[1]
    for _ in range(63):pow_.append(_mul_poly(pow_[-1],2))
    if pow_[-1]!=1 or len(set(pow_[:-1]))!=63:raise RuntimeError('field primitive-element certificate')
    exp=tuple(pow_[:-1]);logs=[-1]*64
    for i,v in enumerate(exp):logs[v]=i
    table=tuple(bytes(_mul_poly(a,b) for b in range(64)) for a in range(64))
    return exp,tuple(logs),table


EXP,LOG,MUL=_field()
CHIEN_POWERS=tuple(tuple(EXP[(-i*q)%63] for i in range(1,8)) for q in range(ACTIVE))


def _div(a,b):
    if not b:raise ValueError('GF64 division by zero')
    return 0 if not a else EXP[(LOG[a]-LOG[b])%63]


def _measurement_basis(rows):
    basis={}
    for i,r in enumerate(rows):
        mask=1<<i
        while r:
            h=r.bit_length()-1
            if h not in basis:basis[h]=(r,mask);break
            bit,witness=basis[h];r^=bit;mask^=witness
        else:raise ValueError('dependent measured checks')
    return basis


def _express(row,basis):
    out=0
    while row:
        h=row.bit_length()-1
        if h not in basis:raise ValueError('BCH root row not in measured-check span')
        bit,witness=basis[h];row^=bit;out^=witness
    return out


def _root_rows(e):
    values=[EXP[(e*q)%63] for q in range(ACTIVE)]
    return tuple(sum(((v>>b)&1)<<q for q,v in enumerate(values)) for b in range(6))


def _measured_syndrome(mask,rows):
    return sum(parity(mask,g)<<i for i,g in enumerate(rows))


def _berlekamp_massey(s):
    """Minimal recurrence of consecutive field syndromes; ascending polynomial."""
    n=len(s);c=[1]+[0]*n;b=[1]+[0]*n;length=0;shift=1;old=1
    for i in range(n):
        delta=s[i]
        for j in range(1,length+1):delta^=MUL[c[j]][s[i-j]]
        if not delta:shift+=1;continue
        prev=c.copy();coef=_div(delta,old);row=MUL[coef]
        for j in range(n+1-shift):c[j+shift]^=row[b[j]]
        if 2*length<=i:length=i+1-length;b=prev;old=delta;shift=1
        else:shift+=1
    return tuple(c[:length+1])


def _chien(poly):
    degree=len(poly)-1
    if not degree:return 0
    if degree==1:return (1<<LOG[poly[1]]) if poly[1] else None
    if not poly[-1]:return None
    roots=0;rows=[MUL[c] for c in poly[1:]]
    for q,powers in enumerate(CHIEN_POWERS):
        value=1
        for row,power in zip(rows,powers):value^=row[power]
        if value==0:roots|=1<<q
    return roots if roots.bit_count()==degree else None


@dataclass(frozen=True)
class BCHAxis:
    """Compile check-to-root linear map, then decode only measured syndromes."""
    checks: tuple
    root_start: int
    radius: int
    spectator: str
    graph_mask: int=0
    hybrid_radius: int=0
    _root_masks: tuple=field(init=False,repr=False)
    _root_tables: tuple=field(init=False,repr=False,compare=False)
    _low_table: object=field(init=False,repr=False,compare=False)
    _spectator_mask: int=field(init=False,repr=False)

    def __post_init__(self):
        rows=tuple(self.checks)
        if len(rows)>64 or any(type(v) is not int or not 0<v<1<<64 for v in rows):raise ValueError('measured check domain')
        if type(self.root_start) is not int or not 0<=self.root_start<63 or type(self.radius) is not int or not 1<=self.radius<=7:raise ValueError('BCH root/radius domain')
        if self.spectator not in ('detect','ignore','effective_x','lift_z'):raise ValueError('spectator mode')
        if type(self.graph_mask) is not int or not 0<=self.graph_mask<SPECTATOR or (self.spectator in ('detect','ignore') and self.graph_mask):raise ValueError('spectator graph domain')
        if type(self.hybrid_radius) is not int or not 0<=self.hybrid_radius<=min(2,self.radius):raise ValueError('hybrid radius domain')
        if self.spectator=='ignore' and any(v&SPECTATOR for v in rows):raise ValueError('ignored spectator is measured')
        basis=_measurement_basis(rows)
        def roots(e):
            base=_root_rows(e)
            if self.spectator=='effective_x':return tuple(r|(SPECTATOR if parity(r,self.graph_mask) else 0) for r in base)
            return base
        root_masks=tuple(tuple(_express(r,basis) for r in roots((self.root_start+i)%63)) for i in range(2*self.radius))
        sm=_express(SPECTATOR,basis) if self.spectator=='detect' else (_express(SPECTATOR|self.graph_mask,basis) if self.spectator=='lift_z' else 0)
        # Replay every certificate row, not just elimination success.
        def replay(mask):
            v=0
            for i,r in enumerate(rows):
                if mask>>i&1:v^=r
            return v
        if any(replay(w)!=r for i,group in enumerate(root_masks) for w,r in zip(group,roots((self.root_start+i)%63))) or (sm and replay(sm)!=(SPECTATOR|(self.graph_mask if self.spectator=='lift_z' else 0))):raise RuntimeError('BCH root map certificate mismatch')
        # Pack 6 bits per field syndrome into one Python integer; a few byte
        # table lookups replace per-root/per-bit parity loops at query time.
        cols=tuple(sum(((m>>j)&1)<<(6*i+b) for i,g in enumerate(root_masks) for b,m in enumerate(g)) for j in range(len(rows)))
        object.__setattr__(self,'checks',rows);object.__setattr__(self,'_root_masks',root_masks);object.__setattr__(self,'_spectator_mask',sm)
        object.__setattr__(self,'_root_tables',byte_tables(cols))
        low={0:0}
        if self.hybrid_radius:
            cs=[_measured_syndrome(1<<q,rows) for q in range(64)]
            for w in range(self.hybrid_radius+1):
                for pos in combinations(range(ACTIVE),w):
                    syn=mask=0
                    for q in pos:syn^=cs[q];mask|=1<<q
                    choices=((syn,mask),(syn^cs[63],mask|SPECTATOR)) if self.spectator in ('detect','lift_z') else ((syn,mask),)
                    for key,v in choices:
                        if key in low and low[key]!=v:raise RuntimeError('ambiguous certified low-weight table')
                        low[key]=v
            # Independently replay the full measured syndrome of every cached
            # representative once; immutable lookup is then a certified fast path.
            if any(_measured_syndrome(mask,rows)!=key for key,mask in low.items()):raise RuntimeError('low-weight table certificate mismatch')
        object.__setattr__(self,'_low_table',MappingProxyType(low))

    @property
    def map_masks(self):
        return self._root_masks

    @property
    def low_table_entries(self):
        return len(self._low_table)

    def _syndrome_domain(self,syn):
        if type(syn) is not int or not 0<=syn<1<<len(self.checks):raise ValueError('measured syndrome range')

    def field_syndromes(self,syn):
        self._syndrome_domain(syn)
        packed=dense_signature(syn,self._root_tables)
        return tuple((packed>>(6*i))&63 for i in range(2*self.radius))

    def decode(self,syn):
        """Return verified bounded representative or None; never uses true error mask."""
        self._syndrome_domain(syn)
        cached=self._low_table.get(syn)
        if cached is not None:return cached
        sequence=self.field_syndromes(syn);poly=_berlekamp_massey(sequence)
        if len(poly)-1>self.radius:return None
        mask=_chien(poly)
        if mask is None or mask.bit_count()>self.radius:return None
        spectator_bit=parity(syn,self._spectator_mask)
        if self.spectator=='lift_z':spectator_bit^=parity(mask,self.graph_mask)
        if spectator_bit:mask|=SPECTATOR
        # The complete measured syndrome, including arbitrary extra commuting checks,
        # must agree. Magnitudes are binary ones, not inferred non-binary values.
        if _measured_syndrome(mask,self.checks)!=syn:return None
        return mask


@dataclass(frozen=True)
class BCHMultiCSSDecoder:
    """Syndrome-only X/Z algebraic decoder for certified consecutive-root geometry."""
    code: MultiCSSCode
    root_x: int=1
    radius_x: int=6
    root_z: int=1
    radius_z: int=3
    spectator_x_mask: object=None
    hybrid_radius: int=0
    physical_min_weight: bool=False
    x_axis: BCHAxis=field(init=False,repr=False)
    z_axis: BCHAxis=field(init=False,repr=False)

    def __post_init__(self):
        if not isinstance(self.code,MultiCSSCode) or self.code.n!=64:raise ValueError('63+1 multi-CSS geometry required')
        if type(self.physical_min_weight) is not bool or (self.physical_min_weight and self.spectator_x_mask is None):raise ValueError('physical graph-X route requires explicit graph mask')
        if self.spectator_x_mask is None:
            if any(v&SPECTATOR for v in (*self.code.lx,*self.code.lz)):raise ValueError('spectator is not fixed')
            xa=BCHAxis(self.code.sz,self.root_x,self.radius_x,'detect',hybrid_radius=self.hybrid_radius)
            za=BCHAxis(self.code.sx,self.root_z,self.radius_z,'ignore',hybrid_radius=self.hybrid_radius)
        else:
            t=self.spectator_x_mask
            if type(t) is not int or not 0<=t<SPECTATOR:raise ValueError('spectator graph mask')
            # Existence of this actual X stabilizer makes X_spectator equivalent
            # to X on T. Z_spectator is lifted by its syndrome and active repair.
            _express(SPECTATOR|t,_measurement_basis(self.code.sx))
            xa=BCHAxis(self.code.sz,self.root_x,self.radius_x,'effective_x',t,self.hybrid_radius)
            za=BCHAxis(self.code.sx,self.root_z,self.radius_z,'lift_z',t,self.hybrid_radius)
        object.__setattr__(self,'x_axis',xa);object.__setattr__(self,'z_axis',za)

    def decode_x(self,syn):
        """Effective BCH X route, or optional minimum *physical* weight graph-X.

        With graph X stabilizer S|T, a physical error (a,s) has effective
        active mask a XOR s*T. Try both spectator values, decode the active
        BCH syndrome only, lift, and verify the full original syndrome. If
        no candidate has physical weight <= radius_x, abstain. A tie is
        resolved deterministically by integer mask; it may be a logical tie.
        """
        self.x_axis._syndrome_domain(syn)
        if not self.physical_min_weight:return self.x_axis.decode(syn)
        candidates=[]
        spectator_syndrome=_measured_syndrome(SPECTATOR,self.code.sz)
        for bit,shift in ((0,0),(SPECTATOR,spectator_syndrome)):
            active=self.x_axis.decode(syn^shift)
            if active is None or active&SPECTATOR:continue
            physical=active|bit
            if physical.bit_count()<=self.radius_x and _measured_syndrome(physical,self.code.sz)==syn:candidates.append(physical)
        return min(candidates,key=lambda v:(v.bit_count(),v)) if candidates else None

    def decode_z(self,syn):
        return self.z_axis.decode(syn)

    def representative(self,syn):
        if type(syn) is not tuple or len(syn)!=2:raise ValueError('syndrome pair')
        self.x_axis._syndrome_domain(syn[0]);self.z_axis._syndrome_domain(syn[1])
        x=self.decode_x(syn[0]);z=self.decode_z(syn[1])
        return None if x is None or z is None else (x,z)

    def correct(self,sector):
        """Actual affine-sector update; abstention leaves state and framing unchanged."""
        if not isinstance(sector,MultiCSSSector) or sector.code!=self.code:raise ValueError('decoder mismatch')
        syn=sector.syndrome();rep=self.representative(syn)
        if rep is None:return None
        x,z=sector.x^rep[0],sector.z^rep[1]
        if self.code.syndrome(x,z)!=(0,0):raise RuntimeError('decoder residual syndrome')
        # Avoid allocating/permuting all 2**k logical amplitudes when the residual
        # is a stabilizer (usual correctable case). Preserve the Pauli product phase.
        if self.code.logical_masks(x,z)==(0,0):
            sign=sector.sign*(-1 if parity(rep[1],sector.x) else 1)
            if sign<0:sector.state=-sector.state
            sector.x=sector.z=0;sector.sign=1
        else:
            sector.pauli(*rep).canonicalize()
        return syn
