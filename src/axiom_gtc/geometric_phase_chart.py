"""Opt-in affine phase-chart observable compiler.

Uniform superposition on b+G F2^k, with real parity-phase generators.
Exact GF(2) identities; floating-point trigonometric evaluation. Never
enumerates the physical state. A work cap refuses hard residual contractions.
"""
from collections import defaultdict
from dataclasses import dataclass
import math


class ChartLimit(ValueError):
    """Residual exact contraction exceeds the requested work budget."""


def _par(a, b):
    return (a & b).bit_count() & 1


def _reduce(v, pivots):
    tag = 0
    while v:
        p = v.bit_length() - 1
        if p not in pivots:
            break
        w, t = pivots[p]
        v ^= w
        tag ^= t
    return v, tag


def _project(v, generators):
    return sum(_par(v, g) << i for i, g in enumerate(generators))


def _xor_selected(values, mask):
    out = 0
    while mask:
        b = mask & -mask
        out ^= values[b.bit_length()-1]
        mask ^= b
    return out


@dataclass(frozen=True)
class PhaseChart:
    n: int
    basis: tuple
    offset: int = 0
    terms: tuple = ()

    def __post_init__(self):
        if type(self.n) is not int or not 1 <= self.n <= 4096:
            raise ValueError("chart width")
        basis = tuple(self.basis)
        terms = tuple((m, float(t)) for m,t in self.terms)
        for mask in (self.offset, *basis, *(m for m,_ in terms)):
            self._check_mask(mask)
        if any(not math.isfinite(t) for _, t in terms):
            raise ValueError("finite phase required")
        p = {}
        for j,g in enumerate(basis):
            v, tag = _reduce(g, p)
            if not v:
                raise ValueError("dependent chart generators")
            p[v.bit_length()-1] = v, tag ^ (1 << j)
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "_pivots", p)
        identity = len(basis) == self.n and all(g == 1<<j for j,g in enumerate(basis))
        object.__setattr__(self, "_identity", identity)
        projected = defaultdict(list)
        for mask,t in terms:
            m = mask if identity else _project(mask,basis)
            # Ignore m=0 (global phase). Normalize to physical projective
            # period pi before doubling, including very large finite angles.
            if m:
                a = math.remainder(t,math.pi)
                projected[m].append(-a if _par(mask,self.offset) else a)
        object.__setattr__(self, "_projected_terms", tuple(
            (m,2*math.remainder(math.fsum(ts),math.pi))
            for m,ts in sorted(projected.items()) if math.fsum(ts)!=0.0))

    @classmethod
    def from_program(cls,n,basis,offset,operations):
        """Compile X/CX/SWAP and exp(i theta Z^mask) on an affine chart.

        Each classical reversible *basis permutation* conjugates the phase
        characters, preserving all relative phases. Arbitrary internal H/RX
        and general entangling rotations are deliberately not admitted.
        """
        start=cls(n,basis,offset)
        basis=list(start.basis);terms=[]
        def wire(q):
            if type(q) is not int or not 0 <= q < n:
                raise ValueError("wire outside chart")
        for op in operations:
            if len(op)==3 and op[0]=="phase":
                _,m,t=op
                start._check_mask(m)
                t=float(t)
                if not math.isfinite(t):raise ValueError("finite phase required")
                terms.append((m,t))
            elif len(op)==2 and op[0]=="x":
                _,q=op;wire(q)
                offset ^= 1<<q
                terms=[(m,-a if m>>q&1 else a) for m,a in terms]
            elif len(op)==3 and op[0] in ("cx","swap"):
                kind,a,b=op;wire(a);wire(b)
                if a==b:raise ValueError("distinct wires required")
                def fx(v):
                    if kind=="cx":return v^(((v>>a)&1)<<b)
                    return v^(((v>>a^v>>b)&1)*((1<<a)|(1<<b)))
                def fz(v):
                    if kind=="cx":return v^(((v>>b)&1)<<a)
                    return fx(v)
                basis=[fx(v) for v in basis];offset=fx(offset)
                terms=[(fz(m),theta) for m,theta in terms]
            else:
                raise ValueError("unsupported phase-chart operation")
        return cls(n,basis,offset,terms)

    def _check_mask(self, v):
        if type(v) is not int or not 0 <= v < (1 << self.n):
            raise ValueError("mask outside chart")

    def pauli(self, x, z=0, *, max_work=1_000_000):
        """Return <i^wt(x&z) X^x Z^z> and an auditable contraction ledger."""
        self._check_mask(x)
        self._check_mask(z)
        if type(max_work) is not int or max_work < 1:
            raise ValueError("positive work cap required")
        residual,shift = (0,x) if self._identity else _reduce(x,self._pivots)
        if residual:
            return 0j, {"route":"orthogonal_support", "work":0}
        # Only parity generators odd under x survive the phase difference.
        entries = [(m,t) for m,t in self._projected_terms if t != 0.0 and _par(m,shift)]
        target = z if self._identity else _project(z,self.basis)
        phase = (1j)**((x&z).bit_count()%4) * (-1 if _par(z,self.offset) else 1)
        value, ledger = _coefficient(entries, target, max_work)
        ledger.update({"support_dimension":len(self.basis), "active_generators":len(entries),
                       "input_generators":len(self.terms)})
        return phase*value, ledger

    def pauli_partitioned(self, x, z, internal_coordinates, *, max_work=1_000_000):
        """Contract an explicitly supplied small character-coordinate subspace.

        Eliminate the external coordinates in GF(2), sum only valid
        external subsets, and look up a Walsh table of the internal phase
        function. Useful for CSS logical vs stabilizer coordinates. The
        partition is an input, not a discovered property or fault tolerance.
        """
        self._check_mask(x);self._check_mask(z)
        if type(internal_coordinates) is not int or not 0 <= internal_coordinates < (1<<len(self.basis)):
            raise ValueError("internal coordinate range")
        if type(max_work) is not int or max_work<1:
            raise ValueError("positive work cap required")
        d=internal_coordinates.bit_count()
        if d>20:
            raise ChartLimit("internal Walsh dimension exceeds 20")
        residual,shift=(0,x) if self._identity else _reduce(x,self._pivots)
        if residual:return 0j,{"route":"orthogonal_support","work":0}
        target=z if self._identity else _project(z,self.basis)
        inner=[];outer=[]
        for m,t in self._projected_terms:
            if t==0.0 or not _par(m,shift):continue
            (outer if m&~internal_coordinates else inner).append((m,t))
        pivots={};kernels=[]
        for j,(m,t) in enumerate(outer):
            remainder,tag=_reduce(m&~internal_coordinates,pivots)
            if remainder:pivots[remainder.bit_length()-1]=remainder,tag^(1<<j)
            else:kernels.append(tag^(1<<j))
        remainder,choice=_reduce(target&~internal_coordinates,pivots)
        if remainder:return 0j,{"route":"outside_external_span","work":0}
        count=1<<len(kernels)
        work=(len(inner)+d+1)*(1<<d)+(len(outer)+1)*count
        if work>max_work:raise ChartLimit("partitioned chart contraction exceeds max_work")
        # Only the specified small coordinate subspace is materialized.
        import numpy as np
        bitpos=[j for j in range(len(self.basis)) if internal_coordinates>>j&1]
        def compact(m):return sum(((m>>j)&1)<<i for i,j in enumerate(bitpos))
        idx=np.arange(1<<d,dtype=np.uint64)
        phases=np.zeros(1<<d)
        for m,t in inner:
            v=idx & np.uint64(compact(m))
            # Portable across NumPy 1.x/2.x.
            for k in (32,16,8,4,2,1):v ^= v>>np.uint64(k)
            phases+=t*(1-2*(v&1).astype(np.int8))
        table=np.exp(1j*phases)
        for bit in range(d):
            view=table.reshape(-1,2,1<<bit)
            a,b=view[:,0,:].copy(),view[:,1,:].copy()
            view[:,0,:]=a+b;view[:,1,:]=a-b
        table/=(1<<d)
        coeff=[(compact(m),math.cos(t),1j*math.sin(t)) for m,t in outer]
        base=compact(target);real=[];imag=[]
        for assignment in range(count):
            selected=choice^_xor_selected(kernels,assignment)
            key=base;value=1+0j
            for j,(m,a,b) in enumerate(coeff):
                if selected>>j&1:key^=m;value*=b
                else:value*=a
            value*=table[key]
            real.append(value.real);imag.append(value.imag)
        phase=(1j)**((x&z).bit_count()%4)*(-1 if _par(z,self.offset) else 1)
        return phase*complex(math.fsum(real),math.fsum(imag)),{
            "route":"partitioned_character_quotient","work":work,"internal_rank_bound":d,
            "external_rank":len(pivots),"external_nullity":len(kernels),
            "external_solutions":count,"internal_coefficients":1<<d}

    def pauli_derivative(self, x, z, term, *, max_work=1_000_000):
        """Analytic parameter-shift derivative of one real phase angle.

        The angle enters through exp(i theta Z^mask), whose frequencies in
        an expectation are {0, +/-2}. Two exact chart evaluations suffice.
        The work cap applies to each of the two evaluations.
        """
        self._check_mask(x)
        self._check_mask(z)
        if type(term) is not int or not 0 <= term < len(self.terms):
            raise ValueError("term index")
        if type(max_work) is not int or max_work < 1:
            raise ValueError("positive work cap required")
        m,t=self.terms[term]
        if not _par(m,x):
            return 0j
        def shifted(delta):
            entries=list(self.terms)
            entries[term]=(m, math.remainder(t,math.pi)+delta)
            return PhaseChart(self.n,self.basis,self.offset,entries).pauli(
                x,z,max_work=max_work)[0]
        return shifted(math.pi/4)-shifted(-math.pi/4)


def _components(masks, reduced):
    # Fundamental dependency circuits connect each nonbasis column to its
    # basis columns. Distinct groups then span independent subspaces.
    parent = list(range(len(masks)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for j,tag in reduced.items():
        while tag:
            b=tag & -tag
            parent[find(j)] = find(b.bit_length()-1)
            tag ^= b
    groups=defaultdict(list)
    for j in range(len(masks)):
        groups[find(j)].append(j)
    return list(groups.values())


def _coefficient(entries, target, cap):
    masks = [m for m,_ in entries]
    angles = [a for _,a in entries]
    p, deps, basis = {}, {}, []
    for j,m in enumerate(masks):
        v, tag = _reduce(m,p)
        if v:
            p[v.bit_length()-1] = v, tag ^ (1<<j)
            basis.append(j)
        else:
            deps[j] = tag
    residual, choice = _reduce(target,p)
    ledger = {"rank":len(basis), "nullity":len(deps), "components":[], "work":0}
    if residual:
        ledger["route"]="outside_character_span"
        return 0j, ledger
    groups = _components(masks,deps)
    ledger["route"]="character_quotient"
    # Preflight all work before evaluating any component. Cost is a bound
    # on local coefficient/phase factor evaluations, not wall-clock cycles.
    plans=[]
    for group in groups:
        free=[j for j in group if j in deps]
        piv=[j for j in group if j not in deps]
        rank,nul=len(piv),len(free)
        route="dual" if nul <= rank else "primal"
        work=len(group)*(1<<min(rank,nul))
        ledger["work"] += work
        if ledger["work"] > cap:
            raise ChartLimit("exact chart contraction exceeds max_work")
        plans.append((group,free,piv,route))
        ledger["components"].append({"rank":rank,"nullity":nul,"route":route,"work":work})
    answer=1+0j
    for group,free,piv,route in plans:
        value=0j
        if route=="dual":
            factors={j:(math.cos(angles[j]),1j*math.sin(angles[j])) for j in group}
            # A particular subset solution plus all kernel basis vectors.
            # Each dependency mask contains only earlier independent columns.
            kernels=[(1<<j)^deps[j] for j in free]
            real,imag=[],[]
            for a in range(1<<len(free)):
                word=choice ^ _xor_selected(kernels,a)
                product=1+0j
                for j in group:
                    product *= factors[j][(word>>j)&1]
                real.append(product.real);imag.append(product.imag)
            value=complex(math.fsum(real),math.fsum(imag))
        else:
            # Enumerate assignments to independent characters: dependent
            # characters are products specified by their basis coefficients.
            coordinates={j:sum(((deps.get(j,1<<j)>>v)&1)<<i
                               for i,v in enumerate(piv)) for j in group}
            target_coords=sum(((choice>>v)&1)<<i for i,v in enumerate(piv))
            real,imag=[],[]
            for a in range(1<<len(piv)):
                t=math.fsum(-angles[j] if _par(a,coordinates[j]) else angles[j] for j in group)
                s=-1 if _par(a,target_coords) else 1
                real.append(s*math.cos(t));imag.append(s*math.sin(t))
            value=complex(math.fsum(real),math.fsum(imag))/(1<<len(piv))
        answer *= value
    return answer,ledger
