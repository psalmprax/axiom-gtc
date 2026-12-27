"""Exact admission of Pauli exponential factors; numerical evaluation only after certificate."""
from dataclasses import dataclass
from collections import defaultdict
from math import sqrt,cos,sin,exp
import cmath

@dataclass(frozen=True)
class Pauli:
    x:int
    z:int
    def __post_init__(self):
        if type(self.x)!=int or type(self.z)!=int or min(self.x,self.z)<0: raise ValueError('bad masks')
    @property
    def phase(self): return (1j)**((self.x&self.z).bit_count()%4)
    def anticommutes(self,q):return ((self.x&q.z).bit_count()+(self.z&q.x).bit_count())&1
    def action(self,i): return i^self.x, self.phase*(-1 if (self.z&i).bit_count()&1 else 1)

def clean(terms):
    d=defaultdict(int)
    for p,w in terms:
        if type(w)!=int: raise ValueError('integer coefficients required for exact certificate')
        d[p]+=w
    return {p:w for p,w in d.items() if w}

def components(d):
    pending=set(d); groups=[]
    while pending:
        seed=min(pending,key=lambda p:(p.x,p.z)); pending.remove(seed); g=[seed]
        for p in g:
            nxt=sorted([q for q in pending if p.anticommutes(q)],key=lambda p:(p.x,p.z));g.extend(nxt);pending.difference_update(nxt)
        groups.append(g)
    return groups

def square(d):
    # Multiplication in Hermitian Pauli basis, exact Gaussian integer phase.
    # use integer real/imag pair not floating arithmetic
    vals=defaultdict(lambda:[0,0]); phases=((1,0),(0,1),(-1,0),(0,-1))
    for p,a in d.items():
        for q,b in d.items():
            r=Pauli(p.x^q.x,p.z^q.z)
            k=((p.x&p.z).bit_count()+(q.x&q.z).bit_count()-(r.x&r.z).bit_count()+2*(p.z&q.x).bit_count())%4
            u,v=phases[k];vals[r][0]+=a*b*u;vals[r][1]+=a*b*v
    if any(v for u,v in vals.values()):raise AssertionError('not Hermitian squared')
    return {p:u for p,(u,v) in vals.items() if u}

def compile_operator(terms):
    d=clean(terms); c=d.pop(Pauli(0,0),0); groups=[]
    for g in components(d):
        sub={p:d[p] for p in g}; sq=square(sub); radius2=sq.pop(Pauli(0,0),0)
        if sq or radius2<=0: raise ValueError('non-scalar square; exact route refused')
        groups.append((sub,radius2))
    return c,groups

def evaluate_sparse(compiled,state,t,cap=1_000_000):
    c,groups=compiled; prev={i:complex(v) for i,v in state.items() if v};metrics=[]
    if type(cap)!=int or cap<1 or len(prev)>cap:raise ValueError('support budget exceeded')
    if any(type(i)!=int or i<0 for i in prev):raise ValueError('invalid sparse basis index')
    for d,r2 in groups:
        r=sqrt(r2); a=cos(t*r); b=-1j*sin(t*r)/r; out=defaultdict(complex)
        for i,v in prev.items():
            out[i]+=a*v
            for p,w in d.items():
                k,f=p.action(i);out[k]+=b*w*f*v
                if len(out)>cap:raise ValueError('support budget exceeded')
        prev={i:v for i,v in out.items() if v}
        if len(prev)>cap: raise ValueError('support budget exceeded')
        metrics.append(len(prev))
    scalar=cmath.exp(-1j*t*c)
    return {i:scalar*v for i,v in prev.items()},metrics

def jw_block(offset,width,weights):
    # 2m pairwise anticommuting Majorana words plus parity, with exact integer coeffs.
    words=[]
    for j in range(width):
        x=1<<(offset+j); z=((1<<j)-1)<<offset
        words.extend([Pauli(x,z),Pauli(x,z|x)])
    words.append(Pauli(0,((1<<width)-1)<<offset));return list(zip(words,weights,strict=True))

def verify_certificate(terms,compiled):
    # Independent verifier via pair commutation, including cancellation for commuting pairs.
    expected=clean(terms);c,groups=compiled
    if expected.pop(Pauli(0,0),0)!=c:return False
    flattened={}
    for d,r2 in groups:
        cross=defaultdict(lambda:[0,0]);r=0
        for i,(p,w) in enumerate(d.items()):
            if p in flattened:return False
            flattened[p]=w;r+=w*w
            for q,v in list(d.items())[i+1:]:
                if p.anticommutes(q):continue
                pr=Pauli(p.x^q.x,p.z^q.z)
                phase=(p.phase*q.phase/pr.phase)*((-1)**((p.z&q.x).bit_count()&1))
                if phase.imag:return False
                cross[pr][0]+=2*w*v*int(phase.real)
        if r!=r2 or any(u or v for u,v in cross.values()):return False
    for i,(d,_) in enumerate(groups):
        if any(p.anticommutes(q) for p in d for g,_ in groups[i+1:] for q in g):return False
    return flattened==expected

def _numpy_parity(idx,mask):
    import numpy as np
    x=idx&np.uint64(mask)
    if hasattr(np,'bitwise_count'):return (np.bitwise_count(x)&1).astype(np.int8)
    for shift in (32,16,8,4,2,1):x^=x>>np.uint64(shift)
    return (x&1).astype(np.int8)

def evaluate_dense(compiled,state,t,*,imaginary_time=False):
    """Dense vectorized evaluation; imaginary_time=True computes exp(-tH), not unitary."""
    import numpy as np
    from math import cosh,sinh
    c,groups=compiled; v=np.asarray(state,dtype=np.complex128)
    if v.ndim!=1 or not v.size or v.size&(v.size-1):raise ValueError('state length not power of two')
    idx=np.arange(len(v),dtype=np.uint64)
    for d,r2 in groups:
        r=sqrt(r2)
        a,b=(cosh(t*r),-sinh(t*r)/r) if imaginary_time else (cos(t*r),-1j*sin(t*r)/r)
        out=a*v
        for p,w in d.items():
            if p.x>=len(v) or p.z>=len(v):raise ValueError('operator exceeds state width')
            parity=_numpy_parity(idx,p.z)
            out[idx^np.uint64(p.x)]+=b*w*p.phase*(1-2*parity)*v
        v=out
    return v*(exp(-t*c) if imaginary_time else cmath.exp(-1j*t*c))

def multiply_phase(p,q):
    r=Pauli(p.x^q.x,p.z^q.z)
    exponent=((p.x&p.z).bit_count()+(q.x&q.z).bit_count()-(r.x&r.z).bit_count()+2*(p.z&q.x).bit_count())%4
    return r,(1j)**exponent

def rotation_plan(terms,t,*,optimize=True):
    """For clique components, Pauli-rotation synthesis of time evolution (radian angles).
    Returned order is execution order; global phase included separately.
    More general scalar-square groups can use direct evaluation but this synthesis refuses them.
    """
    c,groups=compile_operator(terms);plan=[]
    from math import atan2,hypot
    for d,r2 in groups:
        words=list(d)
        if optimize:
            pivot=min(words,key=lambda p:(2*max(0,(p.x|p.z).bit_count()-1)+4*sum(max(0,((p.x^q.x)|(p.z^q.z)).bit_count()-1) for q in words if q!=p),p.x,p.z))
            words.remove(pivot);words.insert(0,pivot)
        p=words[0]; a=d[p]; rotations=[]
        if any(not q.anticommutes(r) for i,q in enumerate(words) for r in words[i+1:]):raise ValueError('rotation synthesis requires pairwise anticommutation')
        for q in words[1:]:
            theta=atan2(d[q],a);a=hypot(a,d[q]);axis,phase=multiply_phase(q,p)
            if phase.real or not phase.imag:raise AssertionError('not anti-Hermitian')
            # U=exp(i theta*phase.imag*axis/2); U† therefore rotation +theta*phase.imag/2
            rotations.append((axis,theta*phase.imag/2))
        if len(words)==1:a=d[p]
        plan.extend(rotations);plan.append((p,t*a));plan.extend((q,-angle) for q,angle in reversed(rotations))
    return c,plan

def execute_rotations(plan,state,t):
    import numpy as np
    c,rotations=plan;v=np.asarray(state,dtype=np.complex128);idx=np.arange(len(v),dtype=np.uint64)
    for p,angle in rotations:
        out=cos(angle)*v
        parity=_numpy_parity(idx,p.z)
        out[idx^np.uint64(p.x)]+=-1j*sin(angle)*p.phase*(1-2*parity)*v
        v=out
    return v*cmath.exp(-1j*t*c)

def entangling_gate_count(plan):
    return sum(2*max(0,(p.x|p.z).bit_count()-1) for p,_ in plan[1])
