"""Certified continuous-phase observable execution in a moving Pauli frame.

Pure computational-basis inputs (preparation Cliffords/rotations may be in
the program). Arbitrary finite Pauli rotation angles, and exact rational
multiples of pi. No full Hilbert-state enumeration. This is a classical
observable algorithm, not a general state simulator or quantum advantage.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import math
from .exact_frame_simulator import Pauli
from .exact_symmetry_gate_filter import conjugate_forward

ZERO=(0.,0.)
ONE=(1.,1.)
NEGONE=(-1.,-1.)
INF=math.inf

def _down(x):
    y=math.nextafter(x,-INF)
    if not math.isfinite(y):raise ArithmeticError("interval overflow")
    return y
def _up(x):
    y=math.nextafter(x,INF)
    if not math.isfinite(y):raise ArithmeticError("interval overflow")
    return y
def _plus(a,b):
    if a==ZERO:return b
    if b==ZERO:return a
    return _down(a[0]+b[0]),_up(a[1]+b[1])
def _neg(a):return (-a[1],-a[0])
def _mul(a,b):
    if a==ZERO or b==ZERO:return ZERO
    if a==ONE:return b
    if b==ONE:return a
    if a==NEGONE:return _neg(b)
    if b==NEGONE:return _neg(a)
    products=(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1])
    return _down(min(products)),_up(max(products))
def _mag(a):return max(abs(a[0]),abs(a[1]))
def _sadd(a,b):return a if b==0 else b if a==0 else _up(a+b)

def _sqrt_upper(x):
    if x==0:return 0.
    z=_up(math.sqrt(x))
    while F.from_float(z)**2<F.from_float(x):z=_up(z)
    return z

def _outward(lo,hi):
    a,b=float(lo),float(hi)
    if F.from_float(a)>lo:a=_down(a)
    if F.from_float(b)<hi:b=_up(b)
    return a,b

def _atan_bounds(q,n=48):
    # Alternating arctan series, actual rational bounds with next term.
    x=F(1,q)
    s=sum(((-1)**k*x**(2*k+1)/ (2*k+1) for k in range(n)),F(0))
    next_term=(-1)**n*x**(2*n+1)/(2*n+1)
    return min(s,s+next_term),max(s,s+next_term)

@lru_cache(maxsize=1)
def _pi_bounds():
    a,b=_atan_bounds(5),_atan_bounds(239)
    return 16*a[0]-4*b[1],16*a[1]-4*b[0]

@dataclass(frozen=True)
class PhaseAngle:
    """Angle r + p*pi. Numeric inputs are exact supplied IEEE dyadics."""
    r: F=F(0)
    p: F=F(0)
    def __post_init__(self):
        if type(self.r) not in (int,F) or type(self.p) not in (int,F):
            raise ValueError("use radians() for float input")
        r,p=F(self.r),F(self.p)
        if abs(r)>1_000_000 or any(max(v.numerator.bit_length(),v.denominator.bit_length())>4096 for v in (r,p)):
            raise ValueError("bounded rational angle domain")
        object.__setattr__(self,"r",r);object.__setattr__(self,"p",p%2)
    @classmethod
    def radians(cls,x):
        if type(x) not in (int,float,F) or (type(x) is float and not math.isfinite(x)):
            raise ValueError("invalid real angle")
        return cls(F(x))
    @classmethod
    def pi(cls,n,d=1):
        return cls(F(0),F(n,d))
    def __add__(self,b):
        return PhaseAngle(self.r+b.r,self.p+b.p)
    def __neg__(self):
        return PhaseAngle(-self.r,-self.p)
    def as_float(self):
        return math.remainder(float(self.r)+float(self.p)*math.pi,2*math.pi)

def _angle(a):
    return a if isinstance(a,PhaseAngle) else PhaseAngle.radians(a)

@lru_cache(maxsize=4096)
def certified_trig(a):
    """Enclose cos/sin over the actual rational/dyadic + rational*pi angle.

    Range reduction subtracts an exact multiple of 2*pi. Machin arctan
    bounds enclose pi, Taylor remainder bounds enclose trig functions,
    and endpoints are rounded outwards in IEEE binary64.
    """
    if not a.r and (2*a.p).denominator==1:
        k=int(2*a.p)%4
        return (ONE,ZERO,NEGONE,ZERO)[k],(ZERO,ONE,ZERO,NEGONE)[k]
    pl,pu=_pi_bounds()
    mid=(pl+pu)/2
    k=(a.r+a.p*mid+mid)//(2*mid)
    p=a.p-2*k
    lo=a.r+min(p*pl,p*pu);hi=a.r+max(p*pl,p*pu)
    dyadic=F.from_float(float((lo+hi)/2))
    if abs(dyadic)>4:raise ArithmeticError("range reduction")
    displacement=max(abs(dyadic-lo),abs(dyadic-hi))
    x=dyadic;x2=x*x
    sums=[]
    for parity in (0,1):
        term=F(1) if parity==0 else x
        total=term
        for j in range(1,28):
            deg=2*j+parity
            term=-term*x2/(deg*(deg-1))
            total+=term
        degree=54+parity
        error=abs(x)**(degree+1)/math.factorial(degree+1)+displacement
        sums.append(_outward(max(F(-1),total-error),min(F(1),total+error)))
    return tuple(sums)


def _canonical(p):
    d=(p.p-(p.x&p.z).bit_count())&3
    if d&1:raise ArithmeticError("non-Hermitian Pauli")
    return (p.x,p.z), -1 if d==2 else 1

def _symp(a,b):
    return ((a[0]&b[1]).bit_count()+(a[1]&b[0]).bit_count())&1

def _multiply_i(a,b):
    x,z=a[0]^b[0],a[1]^b[1]
    d=((a[0]&a[1]).bit_count()+(b[0]&b[1]).bit_count()-
       (x&z).bit_count()+2*(a[1]&b[0]).bit_count()+1)&3
    if d&1:raise ArithmeticError("expected anticommuting Paulis")
    return (x,z),-1 if d==2 else 1

def _apply_frame(p,xx,zz):
    out=Pauli(0,0,p.p)
    for mask,images in ((p.x,xx),(p.z,zz)):
        while mask:
            v=mask&-mask;mask^=v;out=out@images[v.bit_length()-1]
    return out

_ARITY={"H":1,"S":1,"SDG":1,"X":1,"Y":1,"Z":1,"CX":2,"CNOT":2,"CZ":2,"SWAP":2}

@dataclass(frozen=True)
class ContinuousProgram:
    n:int
    rotations:tuple
    ximages:tuple
    zimages:tuple
    cliffords:int
    original_rotations:int

    def observable(self,x,z):
        if any(type(m) is not int or not 0<=m<1<<self.n for m in (x,z)):
            raise ValueError("observable mask")
        return _canonical(_apply_frame(Pauli(x,z,(x&z).bit_count()),self.ximages,self.zimages))


def compile_continuous(n,program,*,fold=True):
    """Move all Cliffords into a final tableau; retain noncommuting angles.

    Supported rows: ('R', xmask,zmask,angle), RX/RY/RZ, T/TDG, and
    H,S,SDG,X,Y,Z,CX,CZ,SWAP. R denotes exp(-i*angle*P/2).
    Clifford conjugation and commuting phase combination are exact.
    """
    if type(n) is not int or not 1<=n<=4096:raise ValueError("width")
    xx=[Pauli(1<<j,0) for j in range(n)]
    zz=[Pauli(0,1<<j) for j in range(n)]
    rot=[];nc=nr=0
    for i,row in enumerate(program):
        if i>=100_000 or not isinstance(row,(tuple,list)) or not row:
            raise ValueError("program bound or row")
        op,*w=row
        if op in _ARITY:
            if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
                raise ValueError("Clifford wires")
            inv={"S":"SDG","SDG":"S"}.get(op,op)
            xs={};zs={}
            for q in w:
                xs[q]=_apply_frame(conjugate_forward(Pauli(1<<q,0),inv,*w),xx,zz)
                zs[q]=_apply_frame(conjugate_forward(Pauli(0,1<<q),inv,*w),xx,zz)
            for q in w:xx[q]=xs[q];zz[q]=zs[q]
            nc+=1
            continue
        if op in ("RX","RY","RZ","T","TDG"):
            if len(w)!=(1 if op in ("T","TDG") else 2) or type(w[0]) is not int or not 0<=w[0]<n:
                raise ValueError("rotation wires")
            q=w[0]
            x=(1<<q) if op in ("RX","RY") else 0
            z=(1<<q) if op in ("RY","RZ","T","TDG") else 0
            a=PhaseAngle.pi(1 if op=="T" else -1,4) if op in ("T","TDG") else _angle(w[1])
        elif op=="R" and len(w)==3:
            x,z,a=w;a=_angle(a)
            if any(type(v) is not int or not 0<=v<1<<n for v in (x,z)):
                raise ValueError("rotation mask")
        else:raise ValueError("unsupported operation")
        nr+=1
        if x==z==0:continue # global phase
        p,s=_canonical(_apply_frame(Pauli(x,z,(x&z).bit_count()),xx,zz))
        a=a if s==1 else -a
        if not a.r and not a.p:continue
        merged_at=False
        if fold:
            for j in range(len(rot)-1,max(-1,len(rot)-33),-1):
                oldp,olda=rot[j]
                if oldp==p:
                    try:merged=olda+a
                    except ValueError:break
                    del rot[j]
                    if merged.r or merged.p:rot.insert(j,(p,merged))
                    merged_at=True
                    break
                if _symp(oldp,p):break
        if not merged_at:rot.append((p,a))
    return ContinuousProgram(n,tuple(rot),tuple(xx),tuple(zz),nc,nr)


def _reduce(v,rows):
    while v:
        p=v.bit_length()-1
        if p not in rows:return v
        v^=rows[p]
    return 0

def _prefix_spaces(rot):
    rows={};out=[{}]
    for (x,z),a in rot:
        v=_reduce(x,rows)
        if v:
            # Standard echelon: reduce all available higher pivots; after
            # first missing high pivot, lower components may remain.
            rows={**rows,v.bit_length()-1:v}
        out.append(rows)
    return out

def _quotient(p,rows,b,ordered=None):
    x,z=p
    u=0
    for k,row in (ordered if ordered is not None else sorted(rows.items())):
        if (row&(z^u)).bit_count()&1:u|=1<<k
    s=z^u
    d=((x&z).bit_count()-(x&u).bit_count())&3
    if d&1:raise ArithmeticError("symmetry quotient parity")
    sign=-1 if ((d//2+(s&b).bit_count())&1) else 1
    return (x,u),sign

def _add_term(dest,p,val):
    dest[p]=_plus(dest.get(p,ZERO),val)
    if dest[p]==ZERO:dest.pop(p)

def _discard_bound(items,cliques):
    l1=0.
    for p,v in items:l1=_sadd(l1,_mag(v))
    if not cliques or len(items)>1024:return l1,l1,0
    # Greedy anticommuting clique cover. Each group has exact scalar square;
    # every pair is checked before membership. Remaining groups use triangle.
    groups=[];squared=[]
    for p,v in sorted(items,key=lambda row:(-_mag(row[1]),row[0])):
        mag=_mag(v)
        k=next((k for k,g in enumerate(groups) if all(_symp(p,q) for q in g)),None)
        if k is None:
            k=len(groups);groups.append([]);squared.append(0.)
        groups[k].append(p)
        squared[k]=_sadd(squared[k],_up(mag*mag))
    bound=0.
    for s in squared:bound=_sadd(bound,_sqrt_upper(s))
    return min(bound,l1),l1,len(groups)


def _single(rot,obs,b,cap,reachability,quotient,cliques,work_budget):
    spaces=_prefix_spaces(rot)
    vals={obs:ONE}
    stats={"peak_retained":1,"peak_expanded":1,"contributions":0,"reachability_pruned":0,
           "quotient_merges":0,"discarded_terms":0,"drop_bound":0.,"l1_drop_bound":0.,
           "discard_events":0,"anticommuting_groups":0,"work_limit":False,"early_full_interval":False}
    def compress(values,rows):
        dst={}
        ordered=tuple(sorted(rows.items())) if quotient else ()
        for p,v in values.items():
            if reachability and _reduce(p[0],rows):
                stats["reachability_pruned"]+=1;continue
            if quotient:
                p,s=_quotient(p,rows,b,ordered)
                if p in dst:stats["quotient_merges"]+=1
                if s<0:v=_neg(v)
            _add_term(dst,p,v)
        return dst
    vals=compress(vals,spaces[-1])
    for i in range(len(rot)-1,-1,-1):
        if not vals:break
        if stats["contributions"]+2*len(vals)>work_budget:
            stats["work_limit"]=True
            return (-1.,1.),stats
        axis,a=rot[i];C,S=certified_trig(a)
        new={}
        for p,v in vals.items():
            stats["contributions"]+=1
            if not _symp(axis,p):
                _add_term(new,p,v)
            else:
                _add_term(new,p,_mul(v,C))
                k,s=_multiply_i(axis,p);c=_mul(v,S)
                _add_term(new,k,c if s==1 else _neg(c))
                stats["contributions"]+=1
        stats["peak_expanded"]=max(stats["peak_expanded"],len(new))
        vals=compress(new,spaces[i])
        if len(vals)>cap:
            ordered=sorted(vals.items(),key=lambda row:(-_mag(row[1]),row[0]))
            vals=dict(ordered[:cap]);dropped=ordered[cap:]
            bound,l1,n=_discard_bound(dropped,cliques)
            stats["drop_bound"]=_sadd(stats["drop_bound"],bound)
            stats["l1_drop_bound"]=_sadd(stats["l1_drop_bound"],l1)
            stats["discarded_terms"]+=len(dropped)
            stats["discard_events"]+=1;stats["anticommuting_groups"]+=n
            if stats["drop_bound"]>=2.:
                stats["early_full_interval"]=True
                return (-1.,1.),stats
        stats["peak_retained"]=max(stats["peak_retained"],len(vals))
    value=ZERO
    for (x,z),v in vals.items():
        if not x:value=_plus(value,_neg(v) if (z&b).bit_count()&1 else v)
    radius=stats["drop_bound"]
    a,d=_plus(value,(-radius,radius)) if radius else value
    a,d=max(-1.,a),min(1.,d)
    if a>d:raise ArithmeticError("empty physical expectation interval")
    return (a,d),stats

def _components(rot,obs):
    groups=[]
    for p,_ in rot:
        mask=p[0]|p[1]
        hit=[g for g in groups if g&mask]
        for g in hit:groups.remove(g);mask|=g
        groups.append(mask)
    rest=(obs[0]|obs[1])&~sum(groups)
    if rest:groups.append(rest)
    return [(g,tuple((p,a) for p,a in rot if (p[0]|p[1])&g))
            for g in sorted(groups) if g&(obs[0]|obs[1])]

def _causal_rotations(rot,obs,n,budget=2_000_000):
    """Exact symplectic backward causal cone in the Clifford input frame.

    Every possible Pauli word is in the linear span of the initial observable
    and already activated axes. An axis commuting with the whole span cannot
    change any reachable word. Keep the others and expand the span.
    """
    basis={}
    def insert(p):
        v=p[0]|(p[1]<<n)
        while v:
            k=v.bit_length()-1
            if k not in basis:basis[k]=v;return
            v^=basis[k]
    insert(obs)
    keep=[];checks=0;mask=(1<<n)-1
    for p,a in reversed(rot):
        active=False
        for v in basis.values():
            checks+=1
            if checks>budget:
                return rot,{"cone_skipped":0,"cone_checks":checks,"cone_rank":None,"cone_budget_fallback":True}
            if _symp(p,(v&mask,v>>n)):
                active=True;break
        if active:
            keep.append((p,a));insert(p)
    keep=tuple(reversed(keep))
    return keep,{"cone_skipped":len(rot)-len(keep),"cone_checks":checks,"cone_rank":len(basis),"cone_budget_fallback":False}


def expectation(program,x,z=0,*,basis=0,max_terms=4096,tolerance=1e-8,
                reachability=True,quotient=True,cliques=True,factorize=True,lightcone=True,max_work=5_000_000):
    """Return rigorous expectation enclosure and admission at requested width.

    At each prefix, only Pauli X masks in the remaining rotation span can
    reach a diagonal observable. Z strings in its orthogonal complement
    stabilize the prefix state and may be quotiented with an exact sign.
    Dropped terms are bounded in operator norm via triangle or a verified
    anticommuting clique cover. Coefficient intervals enclose trig/rounding.
    """
    if type(basis) is not int or not 0<=basis<1<<program.n or type(max_terms) is not int or not 1<=max_terms<=1_000_000:
        raise ValueError("basis or term budget")
    if type(tolerance) not in (float,int) or not math.isfinite(tolerance) or not 0<=tolerance<=2:
        raise ValueError("tolerance")
    if quotient and not reachability:raise ValueError("quotient requires reachability")
    if type(max_work) is not int or not 1<=max_work<=100_000_000:
        raise ValueError("work budget")
    p,sign=program.observable(x,z)
    rotations,cone=_causal_rotations(program.rotations,p,program.n) if lightcone else (program.rotations,{"cone_skipped":0,"cone_checks":0,"cone_rank":None,"cone_budget_fallback":False})
    bound=ONE;ledgers=[];remaining=max_work
    groups=_components(rotations,p) if factorize else [((1<<program.n)-1,rotations)]
    for mask,rot in groups:
        q=(p[0]&mask,p[1]&mask)
        value,stats=_single(rot,q,basis,max_terms,reachability,quotient,cliques,remaining)
        remaining-=stats["contributions"]
        bound=_mul(bound,value)
        ledgers.append({**stats,"factor_wires":mask.bit_count(),"rotations":len(rot)})
    if sign<0:bound=_neg(bound)
    a,d=max(-1.,bound[0]),min(1.,bound[1])
    if a>d:raise ArithmeticError("empty final interval")
    width=_up(d-a) if a!=d else 0.
    return {"lower":a,"upper":d,"estimate":a+(d-a)/2,"diameter":width,
            "admitted":width<=tolerance,"peak_retained":max((s["peak_retained"] for s in ledgers),default=0),
            "peak_expanded":max((s["peak_expanded"] for s in ledgers),default=0),
            "contributions":sum(s["contributions"] for s in ledgers),
            "reachability_pruned":sum(s["reachability_pruned"] for s in ledgers),
            "quotient_merges":sum(s["quotient_merges"] for s in ledgers),
            "discarded_terms":sum(s["discarded_terms"] for s in ledgers),
            "work_limit":any(s["work_limit"] for s in ledgers),
            "factors":ledgers,"active_rotations":len(rotations),**cone,"original_rotations":program.original_rotations,
            "compiled_rotations":len(program.rotations),"cliffords":program.cliffords}


def adaptive_expectation(program,x,z=0,*,basis=0,initial_terms=64,max_terms=8192,
                         tolerance=1e-8,max_work=5_000_000,**options):
    """Refine the finite chart; intersect certified intervals monotonically.

    Counts all attempted expansion work, refuses a falsely precise answer
    when the remaining budget is exhausted. No assumption of convergence at
    a fixed computational cost.
    """
    if any(type(v) is not int for v in (initial_terms,max_terms,max_work)) or not 1<=initial_terms<=max_terms<=1_000_000 or not 1<=max_work<=100_000_000:
        raise ValueError("refinement budgets")
    lo,hi=-1.,1.;cap=initial_terms;attempts=[];work=0
    while True:
        r=expectation(program,x,z,basis=basis,max_terms=cap,tolerance=tolerance,
                      max_work=max(1,max_work-work),**options)
        work+=r["contributions"]
        lo,hi=max(lo,r["lower"]),min(hi,r["upper"])
        if lo>hi:raise ArithmeticError("inconsistent certified refinements")
        width=_up(hi-lo) if lo!=hi else 0.
        attempts.append({"cap":cap,"lower":lo,"upper":hi,"diameter":width,
                         "attempt":r})
        if width<=tolerance or cap==max_terms or work>=max_work or r["work_limit"]:
            break
        cap=min(2*cap,max_terms)
    return {"lower":lo,"upper":hi,"diameter":width,"estimate":lo+(hi-lo)/2,
            "admitted":width<=tolerance,"contributions":work,"attempts":attempts}


def observable_slice(program,x,z=0):
    """Emit the exact observable-specific rotation circuit and readout.

    Unlike the product-input quotient, this symplectic slice preserves
    U^dagger P U as an operator, for *any* input state. It does not preserve
    the complete output state or unrelated observables. The remaining
    rotations are actual unitary operations in the Clifford input frame.
    """
    p,sign=program.observable(x,z)
    rotations,ledger=_causal_rotations(program.rotations,p,program.n)
    return {"rotations":rotations,"readout":p,"sign":sign,**ledger}
