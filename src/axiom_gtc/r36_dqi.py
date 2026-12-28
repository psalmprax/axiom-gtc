"""Bounded binary decoded quantum interferometry and exact BCH syndrome oracle.

This is a sparse coherent, classical simulator. It models the DQI registers,
phases, reversible decoding, postselection and final Walsh-Hadamard, with a bounded multiplexed-RY reference preparation; it is not an efficient
hardware gate synthesis of arbitrary Dicke-state preparation.
"""
from dataclasses import dataclass
from itertools import combinations
from math import comb, sqrt, atan2, cos, sin
import numpy as np

MODULI = {3:0xb, 4:0x13, 5:0x25, 6:0x43}


def mul(a,b,r):
    p=MODULI[r]; out=0
    while b:
        if b&1: out ^= a
        b >>= 1; a <<= 1
        if a & (1<<r): a ^= p
    return out


def cube(a,r): return mul(a,mul(a,a,r),r)


def columns(r):
    if r not in MODULI:raise ValueError("unsupported field degree")
    return tuple(a | (cube(a,r)<<r) for a in range(1,1<<r))


def support_errors(m,ell):
    if type(m) is not int or type(ell) is not int or not 1<=m<=63 or not 0<=ell<=m or ell>2: raise ValueError('scope: 1..63 clauses, degree <= 2')
    for k in range(ell+1):
        for c in combinations(range(m),k): yield k,sum(1<<j for j in c)


def syndrome(error,cols):
    s=0
    while error:
        bit=error&-error;s ^= cols[bit.bit_length()-1];error ^= bit
    return s


def decoder_table(cols,ell):
    tab={};collisions=0
    for _,y in support_errors(len(cols),ell):
        s=syndrome(y,cols)
        if s in tab:collisions += 1
        else: tab[s]=y
    return tab,collisions


def field_decode(synd,r):
    """Independent root membership identity, invalid syndrome maps to zero."""
    if r not in MODULI or type(synd) is not int or not 0<=synd<1<<(2*r):raise ValueError("unsupported syndrome")
    q=1<<r; s=synd&(q-1); t=synd>>r
    if not s:return 0
    transformed=t ^ cube(s,r); a_mask=0
    for a in range(1,q):
        if transformed == mul(s,mul(a,a,r),r)^mul(a,mul(s,s,r),r):
            a_mask |= 1<<(a-1)
    return a_mask


@dataclass(frozen=True)
class Gate:
    target:int
    controls:tuple=()
    negative:int=0

    def __post_init__(self):
        if self.target in self.controls or len(set(self.controls))!=len(self.controls): raise ValueError('non-reversible gate')
        if self.negative < 0 or self.negative >= (1<<len(self.controls)): raise ValueError('polarity mask')


def emit_xor_linear(gates,r,a):
    for i in range(r):
        basis=1<<i
        out=mul(basis,mul(a,a,r),r)^mul(a,mul(basis,basis,r),r)
        for j in range(r):
            if out>>j&1:gates.append(Gate(r+j,(i,)))


def cube_gates(r):
    anf=[cube(x,r) for x in range(1<<r)]
    for i in range(r):
        for mask in range(1<<r):
            if mask>>i&1:anf[mask] ^= anf[mask^(1<<i)]
    gates=[]
    for mask,out in enumerate(anf):
        if out and mask.bit_count()>2:raise AssertionError('GF cube must be quadratic')
        controls=tuple(j for j in range(r) if mask>>j&1)
        for j in range(r):
            if out>>j&1:gates.append(Gate(r+j,controls))
    return gates


def field_decoder_gates(r,gray=True):
    """Reversible y ^= Decoder(s,t); preserve s,t and clean flag.

    Use common t ^= s^3, shared s!=0 flag, and linear membership transforms
    traversed in Gray order. Each output gets one (r+1)-controlled X.
    """
    q=1<<r; n=2*r; m=q-1; flag=n+m
    gates=cube_gates(r); flag_ops=[Gate(flag),Gate(flag,tuple(range(r)),(1<<r)-1)]
    gates+=flag_ops; prev=0
    for j in range(1,q):
        a=j^(j>>1) if gray else j;emit_xor_linear(gates,r,a^prev)
        gates.append(Gate(n+a-1,tuple(range(r,n))+(flag,),(1<<r)-1));prev=a
    emit_xor_linear(gates,r,prev);gates+=list(reversed(flag_ops));gates+=list(reversed(cube_gates(r)))
    return tuple(gates)


def dictionary_gates(table,n,m,shared=False):
    """Exact control baseline; optionally share each syndrome minterm flag."""
    gates=[];controls=tuple(range(n));mask=(1<<n)-1;flag=n+m
    for s,y in sorted(table.items()):
        bits=[i for i in range(m) if y>>i&1]
        if not bits:continue
        neg=mask^s
        if shared:
            gates.append(Gate(flag,controls,neg));gates.extend(Gate(n+i,(flag,)) for i in bits);gates.append(Gate(flag,controls,neg))
        else:gates.extend(Gate(n+i,controls,neg) for i in bits)
    return tuple(gates)


def gate_resource(gates,base_width,flag=False):
    by={}
    for g in gates:by[len(g.controls)]=by.get(len(g.controls),0)+1
    # Standard clean-ancilla ladder: k-control X uses 2k-3 CCX for k>=2.
    # X overhead for negative polarities is unoptimized, not hardware depth.
    max_controls=max(by,default=0)
    return {'controls':{str(k):v for k,v in sorted(by.items())},'gates':len(gates),
            'ccx_equivalent_ladder':sum((2*k-3)*v for k,v in by.items() if k>=2),
            'negative_control_x_overhead':2*sum(g.negative.bit_count() for g in gates),
            'clean_ladder_scratch':max(0,max_controls-2),'total_width_model':base_width+int(flag)+max(0,max_controls-2)}


def decompose_ladder(gates,scratch_start):
    """Explicit all-positive X/CX/CCX implementation with clean scratch ladder."""
    out=[]
    for g in gates:
        negate=[Gate(c) for i,c in enumerate(g.controls) if g.negative>>i&1]
        out.extend(negate);k=len(g.controls)
        if k<=2:out.append(Gate(g.target,g.controls))
        else:
            chain=[Gate(scratch_start,g.controls[:2])]
            for i in range(2,k-1):chain.append(Gate(scratch_start+i-1,(scratch_start+i-2,g.controls[i])))
            out.extend(chain);out.append(Gate(g.target,(scratch_start+k-3,g.controls[-1])));out.extend(reversed(chain))
        out.extend(reversed(negate))
    return tuple(out)


def apply_gates_bits(states,gates):
    """Batch exact computational-basis action of the specified reversible gates."""
    for g in gates:
        if not g.controls:states[:,g.target]^=True;continue
        on=np.ones(len(states),dtype=bool)
        for j,c in enumerate(g.controls):on &= states[:,c] ^ bool(g.negative>>j&1)
        states[:,g.target] ^= on
    return states


def verify_decoder(r):
    cols=columns(r);m=len(cols);n=2*r;size=1<<n
    q=1<<r
    assert all(len({mul(a,b,r) for b in range(q)})==q for a in range(1,q))
    table,collisions=decoder_table(cols,2)
    if collisions:raise AssertionError('structured decoder not injective')
    idx=np.arange(size,dtype=np.uint64)
    init=np.zeros((size,n+m+1),dtype=bool)
    init[:,:n]=((idx[:,None]>>np.arange(n,dtype=np.uint64))&1).astype(bool)
    # Nonzero arbitrary target validates XOR rather than only clean-target mapping.
    rng=np.random.default_rng(36000+r); init[:,n:n+m]=rng.integers(0,2,(size,m),dtype=np.int8).astype(bool)
    truth=np.array([table.get(int(s),0) for s in idx],dtype=np.uint64)
    expected=init.copy();expected[:,n:n+m]^=((truth[:,None]>>np.arange(m,dtype=np.uint64))&1).astype(bool)
    assert all(field_decode(int(s),r)==int(y) for s,y in zip(idx,truth))
    field=field_decoder_gates(r); direct=dictionary_gates(table,n,m); shared=dictionary_gates(table,n,m,True)
    for gates in (field,direct,shared):
        got=apply_gates_bits(init.copy(),gates)
        if not np.array_equal(got,expected):raise AssertionError('decoder action or restoration mismatch')
    # Verify the actual modeled primitive ladder (not just the resource formula).
    field_cost=gate_resource(field,n+m,True);ladder=decompose_ladder(field,n+m+1)
    width=field_cost['total_width_model'];candidate=np.zeros((size,width),dtype=bool)
    candidate[:,:n+m+1]=init;expected_ladder=candidate.copy();expected_ladder[:,:n+m+1]=expected
    assert np.array_equal(apply_gates_bits(candidate,ladder),expected_ladder)
    assert sum(len(g.controls)==2 for g in ladder)==field_cost['ccx_equivalent_ladder']
    return {'r':r,'m':m,'syndrome_bits':n,'field_ladder_all_syndromes_verified':size,'all_syndromes_verified':size,'nonzero_field_multiplier_permutations':q-1,'distinct_support':len(table),'collisions':collisions,
            'field_decoder':field_cost,'field_actual_primitive_gates':len(ladder),'dictionary_direct':gate_resource(direct,n+m),'dictionary_shared':gate_resource(shared,n+m,True)}


def weights(m,ell):
    a=np.zeros((ell+1,ell+1))
    for k in range(ell):a[k,k+1]=a[k+1,k]=sqrt((k+1)*(m-k))
    vals,vecs=np.linalg.eigh(a);w=vecs[:,-1]
    return w*np.sign(w[0]),float(vals[-1])


def fwht(a):
    out=np.asarray(a,dtype=float).copy();n=len(out);size=1
    if not n or n&(n-1):raise ValueError('power-of-two')
    while size<n:
        block=out.reshape(-1,size*2); x=block[:,:size].copy();y=block[:,size:].copy()
        block[:,:size]=x+y;block[:,size:]=x-y;size*=2
    return out/sqrt(n)


def coherent_dqi(cols,n,v,ell,decode=None):
    """Explicit coherent sparse register path; retains unsuccessful residuals.

    Return normalized accepted amplitude and pre-measurement success probability.
    Residual map is exact basis-label simulation of reversible XOR decoding.
    """
    m=len(cols)
    if type(n) is not int or not 1<=n<=12 or any(type(c) is not int or not 0<c<1<<n for c in cols) or type(v) is not int or not 0<=v<1<<m:raise ValueError("bounded DQI input")
    w,_=weights(m,ell)
    tab,collisions=decoder_table(cols,ell)
    if decode is None:decode=lambda s:tab.get(s,0)
    branches={}
    for k,y in support_errors(m,ell):
        amp=w[k]/sqrt(comb(m,k));amp*=(-1 if (v&y).bit_count()%2 else 1)
        s=syndrome(y,cols);residual=y^decode(s)
        row=branches.setdefault(residual,{})
        assert s not in row  # original (y,s) uniquely maps under reversible XOR
        row[s]=amp
    mass=sum(a*a for row in branches.values() for a in row.values())
    assert abs(mass-1.)<1e-12
    accepted=np.zeros(1<<n)
    for s,a in branches.get(0,{}).items():accepted[s]=a
    chance=float(np.dot(accepted,accepted))
    if not chance:raise ValueError('zero postselection probability')
    return fwht(accepted)/sqrt(chance),chance,collisions,branches


def objective(cols,n,v):
    return np.array([sum(((x&col).bit_count()^(v>>i))&1 for i,col in enumerate(cols)) for x in range(1<<n)],dtype=int)


def independent_polynomial(cols,n,v,ell):
    """Independent objective-space Krawtchouk polynomial amplitude evaluation."""
    m=len(cols);w,_=weights(m,ell);u=objective(cols,n,v)
    def poly(unsat):
        return sum(w[k]/sqrt(comb(m,k))*sum((-1)**j*comb(unsat,j)*comb(m-unsat,k-j)
                   for j in range(max(0,k-m+unsat),min(k,unsat)+1)) for k in range(ell+1))
    raw=np.array([poly(int(x)) for x in u])/sqrt(1<<n)
    return raw/np.linalg.norm(raw)


def prefix_rotations(m,ell):
    """Exact bounded coherent positive shell state preparation via prefix RY.

    This is an explicit multiplexed-rotation reference circuit, not optimal
    Dicke synthesis. Number of control inputs and arbitrary angles are retained.
    """
    w,_=weights(m,ell)
    support=[(y,w[k]**2/comb(m,k)) for k,y in support_errors(m,ell)]
    rotations=[]
    for j in range(m):
        buckets={}
        for y,prob in support:
            prefix=y&((1<<j)-1); b=buckets.setdefault(prefix,[0.,0.]);b[(y>>j)&1]+=prob
        for prefix,(p0,p1) in sorted(buckets.items()):
            if p1>0:rotations.append((j,prefix,2*atan2(sqrt(p1),sqrt(p0))))
    return rotations


def dense_register_dqi(cols,n,v,ell,gates,flag):
    """Independent literal full-register trajectory including failed residuals."""
    m=len(cols);w,_=weights(m,ell);width=n+m+int(flag)
    if width>18:raise ValueError('dense validation bounded to <=18 bits')
    index=np.arange(1<<width,dtype=np.uint64);state=np.zeros(1<<width);state[0]=1.
    for j,prefix,angle in prefix_rotations(m,ell):
        ctrl_mask=((1<<j)-1)<<n;target=1<<(n+j)
        pair=index[((index&ctrl_mask)==(prefix<<n))&((index&target)==0)]
        other=pair|target; a=state[pair].copy();b=state[other].copy()
        state[pair]=cos(angle/2)*a-sin(angle/2)*b;state[other]=sin(angle/2)*a+cos(angle/2)*b
    expected=np.zeros_like(state)
    for k,y in support_errors(m,ell):expected[y<<n]=w[k]/sqrt(comb(m,k))
    if np.max(abs(state-expected))>1e-12:raise AssertionError('coherent prefix preparation mismatch')
    for j in range(m):
        if v>>j&1:state[((index>>(n+j))&1)==1]*=-1
    def apply(g):
        on=np.ones(len(index),dtype=bool)
        for j,c in enumerate(g.controls):on &= (((index>>c)&1)!=0) ^ bool(g.negative>>j&1)
        return state[index ^ (on.astype(np.uint64)<<g.target)]
    for i,col in enumerate(cols):
        for j in range(n):
            if col>>j&1:state=apply(Gate(j,(n+i,)))
    for gate in gates:state=apply(gate)
    if flag and np.linalg.norm(state[1<<(n+m):])>1e-12:raise AssertionError('dirty decoder scratch flag')
    # H acts only on syndrome; it commutes with checking residual-zero.
    accepted=fwht(state[:1<<n]);chance=float(np.dot(accepted,accepted))
    return accepted/sqrt(chance),chance,state


def dense_dqi(r,v,ell=2):
    if r!=3:raise ValueError('dense validation bounded to r=3')
    out,chance,_=dense_register_dqi(columns(r),2*r,v,ell,field_decoder_gates(r),True)
    if abs(chance-1.)>1e-12:raise AssertionError('unclean decoder')
    return out


def anf_dictionary_cost(table,n,m):
    """Exploratory stronger canonical Boolean ANF baseline; exact inverse transform."""
    values=[table.get(s,0) for s in range(1<<n)];anf=values.copy()
    def mobius(a):
        for i in range(n):
            for k in range(1<<n):
                if k>>i&1:a[k]^=a[k^(1<<i)]
    mobius(anf); restored=anf.copy();mobius(restored)
    if restored!=values:raise AssertionError('ANF inverse mismatch')
    by={}
    for k,v in enumerate(anf):
        if v:by[k.bit_count()]=by.get(k.bit_count(),0)+v.bit_count()
    largest=max(by,default=0)
    return {'controls':{str(k):v for k,v in sorted(by.items())},'gates':sum(by.values()),
            'ccx_equivalent_ladder':sum((2*k-3)*v for k,v in by.items() if k>=2),
            'total_width_model':n+m+max(0,largest-2),'inverse_truth_table_verified':True}
