"""Coherent marked-coin hypercube walks with certified block symmetry.

The full walk is unitary: Grover diffusion on the direction register at
unmarked vertices, negative identity at marked vertices, followed by the
reversible controlled-bit-flip shift. A quotient is valid only for the
explicit block-Hamming orbit oracle (or a dense table checked exhaustively).
"""
from dataclasses import dataclass
from itertools import product
from math import comb, prod, sqrt
import numpy as np


@dataclass(frozen=True)
class BlockOracle:
    """Membership depends on Hamming weights in contiguous XOR-oriented blocks.

    This is structured simulation input; an opaque black-box is NOT assumed
    to supply its hidden anchor or labels.
    """
    groups: tuple[int, ...]
    anchor: int
    marked: frozenset[tuple[int, ...]]

    def __post_init__(self):
        groups=tuple(self.groups); marked=frozenset(tuple(v) for v in self.marked)
        if not groups or any(type(g) is not int or g <= 0 for g in groups) or sum(groups)>64:
            raise ValueError('positive integral block widths, total <=64 required')
        if type(self.anchor) is not int or not 0<=self.anchor<1<<sum(groups):
            raise ValueError('anchor outside vertex domain')
        if any(len(w)!=len(groups) or any(type(x) is not int or not 0<=x<=g for x,g in zip(w,groups)) for w in marked):
            raise ValueError('invalid marked orbit')
        object.__setattr__(self,'groups',groups);object.__setattr__(self,'marked',marked)

    @property
    def n(self):return sum(self.groups)
    @property
    def vertices(self):return 1<<self.n
    @property
    def marked_vertices(self):return sum(prod(comb(g,w) for g,w in zip(self.groups,cell)) for cell in self.marked)
    def cell(self,vertex):
        if type(vertex) is not int or not 0<=vertex<self.vertices:raise ValueError('vertex outside domain')
        v=vertex^self.anchor;out=[]
        for g in self.groups:
            out.append((v&((1<<g)-1)).bit_count());v>>=g
        return tuple(out)
    def contains(self,vertex):return self.cell(vertex) in self.marked

    @classmethod
    def from_dense_mask(cls,groups,anchor,mask):
        """Refuse the quotient if any cell contains different membership bits."""
        base=cls(tuple(groups),anchor,frozenset());a=np.asarray(mask)
        if base.n>20 or a.shape!=(base.vertices,) or a.dtype!=np.bool_:
            raise ValueError('bounded Boolean mask with complete coverage required')
        by_cell={}
        for v,marked in enumerate(a):
            c=base.cell(v);val=bool(marked)
            if c in by_cell and by_cell[c]!=val:raise ValueError('oracle not orbit invariant')
            by_cell[c]=val
        return cls(base.groups,anchor,frozenset(c for c,v in by_cell.items() if v))


class OrbitWalk:
    """Normalized orbit-arc basis; exact integer certificate validates shift.

    A basis vector is a uniform sum of all directed arcs in a weight cell
    with coin-index block g and current oriented bit b. Cell multiplicity
    is product binomial; arc multiplicity multiplies by the available bits
    of type (g,b). Per-cell Grover coin uses square roots of relative coin
    multiplicities, and the shift permutes entire arc orbits.
    """
    def __init__(self,oracle,max_cells=100_000):
        if not isinstance(oracle,BlockOracle):raise TypeError('structured oracle required')
        if type(max_cells) is not int or max_cells<1 or prod(g+1 for g in oracle.groups)>max_cells:
            raise ValueError('orbit cell budget exceeded')
        self.oracle=oracle;self.cells=tuple(product(*(range(g+1) for g in oracle.groups)))
        self.arc=[];self.arc_index={};self.degeneracy=[];self.coin_multiplicity=[];self.cell_index=[];starts=[];marked=[]
        for i,w in enumerate(self.cells):
            starts.append(len(self.arc));vertices=prod(comb(g,k) for g,k in zip(oracle.groups,w));total=0
            for j,(g,k) in enumerate(zip(oracle.groups,w)):
                for b,m in ((0,g-k),(1,k)):
                    if not m:continue
                    key=(w,j,b);self.arc_index[key]=len(self.arc);self.arc.append(key);self.degeneracy.append(vertices*m);self.coin_multiplicity.append(m);self.cell_index.append(i);marked.append(w in oracle.marked);total+=m
            if total!=oracle.n:raise ArithmeticError('coin multiplicity mismatch')
        if sum(self.degeneracy)!=oracle.vertices*oracle.n:raise ArithmeticError('arc coverage mismatch')
        shift=[]
        for i,(w,j,b) in enumerate(self.arc):
            dst=list(w);dst[j]+=1 if b==0 else -1;k=self.arc_index[(tuple(dst),j,1-b)]
            if self.degeneracy[i]!=self.degeneracy[k]:raise ArithmeticError('non-bijective orbit shift')
            shift.append(k)
        if any(shift[shift[i]]!=i for i in range(len(shift))):raise ArithmeticError('shift not involutive')
        self.shift=np.array(shift,np.intp);self.starts=np.array(starts,np.intp);self.cell_index=np.array(self.cell_index,np.intp)
        self.sc=np.sqrt(np.array(self.coin_multiplicity,float)/oracle.n);self.marked=np.array(marked,bool)
        if sum(d for d,m in zip(self.degeneracy,self.marked) if m)!=oracle.marked_vertices*oracle.n:
            raise ArithmeticError('marked coverage mismatch')
        # The arrays represent compact operations, not a dense walk matrix.
    @property
    def dimension(self):return len(self.arc)
    @property
    def state_bytes(self):return 16*self.dimension
    @property
    def operator_array_bytes(self):return sum(a.nbytes for a in (self.shift,self.starts,self.cell_index,self.sc,self.marked))
    def initial(self):
        return np.sqrt(np.array([d/(self.oracle.vertices*self.oracle.n) for d in self.degeneracy],float)).astype(complex)
    def step(self,state):
        state=np.asarray(state,complex)
        if state.shape!=(self.dimension,):raise ValueError('state shape')
        d=np.add.reduceat(self.sc*state,self.starts);y=2*self.sc*d[self.cell_index]-state
        y[self.marked]=-state[self.marked]
        return y[self.shift]
    def success(self,state):return float(np.square(np.abs(np.asarray(state)[self.marked])).sum())
    def norm_error(self,state):return abs(float(np.vdot(state,state).real)-1.)
    def sample(self,state,rng):
        """Measure orbit, then uniformly sample a micro-vertex in that orbit.

        This uses the certificate's explicit anchor, not an opaque-oracle
        quantum measurement circuit. Membership is independently checked by
        callers on each sampled vertex.
        """
        p=np.square(np.abs(state));p=p/p.sum();idx=int(rng.choice(self.dimension,p=p));w,_,_=self.arc[idx];v=0;offset=0
        for g,k in zip(self.oracle.groups,w):
            for i in rng.choice(g,size=k,replace=False):v|=1<<(offset+int(i))
            offset+=g
        return v^self.oracle.anchor


class DenseWalk:
    """Independent full amplitude comparator, limited to 14 wires by default."""
    def __init__(self,oracle,max_n=14):
        self.oracle=oracle
        if oracle.n>max_n:raise ValueError('dense walk width limit')
        self.marked=np.array([oracle.contains(v) for v in range(oracle.vertices)],bool)
        self.positions=np.arange(oracle.vertices,dtype=np.intp)
        self.directions=np.arange(oracle.n,dtype=np.intp)
        self.xor=self.positions[:,None]^(1<<self.directions[None,:])
    def initial(self):return np.full((self.oracle.vertices,self.oracle.n),1/sqrt(self.oracle.vertices*self.oracle.n),complex)
    def step(self,state):
        a=np.asarray(state,complex)
        if a.shape!=(self.oracle.vertices,self.oracle.n):raise ValueError('dense state shape')
        b=2*a.mean(1,keepdims=True)-a;b[self.marked]=-a[self.marked]
        return b[self.xor,self.directions[None,:]]
    def incoherent_step(self,p):
        """Stochastic walk formed by squaring each micro coin amplitude."""
        n=self.oracle.n;off=4/(n*n);diag=(2/n-1)**2;b=off*np.sum(p,axis=1,keepdims=True)+(diag-off)*p;b[self.marked]=p[self.marked]
        return b[self.xor,self.directions[None,:]]
    def success(self,state):return float(np.square(np.abs(np.asarray(state)[self.marked])).sum())


def lifted(orbit,state):
    """Independent micro-arc expansion for small comparator tests only."""
    o=orbit.oracle
    if o.n>14:raise ValueError('lift width limit')
    state=np.asarray(state);a=np.zeros((o.vertices,o.n),complex);blocks=[]
    for i,g in enumerate(o.groups):blocks.extend([i]*g)
    for v in range(o.vertices):
        w=o.cell(v);x=v^o.anchor
        for d,j in enumerate(blocks):
            idx=orbit.arc_index[(w,j,(x>>d)&1)]
            a[v,d]=state[idx]/sqrt(orbit.degeneracy[idx])
    return a


def structured_backtrack(oracle):
    """Strong informed classical solver: partial weight feasibility pruning.

    Bits are chosen recursively. For each partial assignment, a permitted
    weight tuple must be reachable within remaining per-block bit counts.
    Does not query a quantum oracle or hide the explicit structure.
    """
    groups=oracle.groups;marks=tuple(sorted(oracle.marked));total=oracle.n;calls=0;cell_checks=0
    blocks=tuple(i for i,g in enumerate(groups) for _ in range(g));weights=[0]*len(groups);remaining=list(groups)
    def visit(i,value):
        nonlocal calls,cell_checks
        calls+=1;valid=False
        for cell in marks:
            cell_checks+=1
            if all(w<=x<=w+r for w,x,r in zip(weights,cell,remaining)):
                valid=True;break
        if not valid:return None
        if i==total:return value^oracle.anchor
        j=blocks[i];remaining[j]-=1
        v=visit(i+1,value)
        if v is None:
            weights[j]+=1;v=visit(i+1,value|(1<<i));weights[j]-=1
        remaining[j]+=1
        return v
    answer=visit(0,0)
    if answer is not None and not oracle.contains(answer):raise ArithmeticError('backtracking witness')
    return {'vertex':answer,'nodes':calls,'weight_cell_feasibility_checks':cell_checks,'membership_verified':answer is not None}


def logical_oracle_resources(oracle):
    """Explicit reversible counter/phase-oracle resource census.

    This is a declared multi-controlled logical gate library, not elementary
    physical gates or a fault-tolerant resource estimate. Use clean binary
    counters, a high-to-low controlled increment for each data bit, mark each
    accepted weight tuple with a phase on the equality pattern, and uncompute.
    Equality negative controls and arbitrary coin preparation are explicit
    assumptions. A Grover membership-phase oracle uses the same counters but
    does not condition on the coin register.
    """
    widths=tuple(g.bit_length() for g in oracle.groups)
    gates={str(c):2*sum(g for g,k in zip(oracle.groups,widths) if c<=k)
           for c in range(1,max(widths)+1)}
    ncoin=(oracle.n-1).bit_length();counter_bits=sum(widths)
    return {'counter_widths':widths,'clean_counter_ancillas':counter_bits,
            'data_qubits':oracle.n,'coin_qubits':ncoin,'walk_qubits_before_decomposition':oracle.n+ncoin+counter_bits,
            'counter_compute_uncompute_mcx_by_controls':gates,
            'orientation_x_per_phase_query':2*oracle.anchor.bit_count(),
            'marked_cell_phase_count':len(oracle.marked),
            'walk_phase_equality_bits':counter_bits+ncoin,'grover_phase_equality_bits':counter_bits,
            'walk_shift_mcx_count':oracle.n,'walk_shift_mcx_controls':ncoin,
            'walk_coin_uniform_preparation_calls_per_step':2,
            'walk_coin_zero_reflection_per_step':1,
            'uniform_coin_preparation_exact_hadamards_if_power_of_two':ncoin if oracle.n==1<<ncoin else None,
            'grover_diffusion_reflection_bits':oracle.n,
            'scope':'logical controlled X/phase primitives, negative controls supported; no native gate/depth/ancilla decomposition or arbitrary exact coin-preparation cost'}


def reversible_count_membership(oracle,vertex):
    """Independent reversible-gate emulation of the marked-cell predicate.

    Emulate every conditional increment bit operation and reverse it after
    computing a membership bit; verify counters clean and source unchanged.
    """
    if type(vertex) is not int or not 0<=vertex<oracle.vertices:raise ValueError('vertex outside domain')
    source=vertex^oracle.anchor;offset=0;counts=[];operations=[]
    for g in oracle.groups:
        k=g.bit_length();counter=0;trace=[]
        for bit in range(g):
            control=(source>>(offset+bit))&1
            for j in range(k-1,-1,-1):
                low=(1<<j)-1
                if control and counter&low==low:counter^=1<<j
                trace.append((control,j))
        counts.append(counter);operations.append((counter,trace));offset+=g
    member=tuple(counts) in oracle.marked
    for counter,trace in operations:
        for control,j in reversed(trace):
            low=(1<<j)-1
            if control and counter&low==low:counter^=1<<j
        if counter:raise ArithmeticError('counter uncompute failed')
    return member


def padded_coin_walk_step(oracle,state):
    """Independent qubit-register gate-algebra check of the coined update.

    State shape (2^data,2^coin). Uniform coin preparation is explicit real
    Householder U with U|0>=|uniform-valid-directions>. Apply U†, controlled
    oracle phase on coin zero, zero reflection, and U, then controlled shift.
    Invalid direction states remain a decoupled sector. No claim is made
    here that U is native-gate optimal; this is circuit algebra validation.
    """
    if oracle.n>10:raise ValueError('padded gate-algebra test limited to 10 data bits')
    n=oracle.n;Nc=1<<((n-1).bit_length());a=np.array(state,complex,copy=True)
    if a.shape!=(oracle.vertices,Nc):raise ValueError('padded state shape')
    v=np.zeros(Nc);v[0]=1;v[:n]-=1/sqrt(n);q=float(v@v)
    def prep(x):return x if not q else x-2*(x@v)[:,None]*v[None,:]/q
    a=prep(a)
    marked=np.array([reversible_count_membership(oracle,i) for i in range(oracle.vertices)],bool)
    a[marked,0]*=-1 # Oracle-controlled phase on coin |0> in the rotated basis
    a[:,1:]*=-1 # zero reflection
    a=prep(a)
    ii=np.arange(oracle.vertices,dtype=np.intp)
    for d in range(n):a[:,d]=a[ii^(1<<d),d]
    return a
