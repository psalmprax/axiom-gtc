"""Intrinsic symmetric-tensor rank synthesis of exact pi/4 phase polynomials.

The third Boolean moment tensor T=Σ_(odd m) m⊗m⊗m determines the odd
phase syndrome. Its flattening column space L supports T in all three modes.
Any linear projection onto L fixes T, and projects a parity decomposition
without increasing its odd count. Thus an exact optimum in intrinsic
coordinates is an optimum in the whole physical parity grammar.

A second polynomial route certifies rank-tight decompositions using the
quadratic moment Q and slice operators S_i Q^-1. When recovery gives r
rank-one terms and flattening rank r, the lower bound is attained. Failure
is explicitly not an optimum. All emitted phase laws are algebraically
verified with compact bit-plane moments, not floating-point samples.
"""
from dataclasses import dataclass
from functools import lru_cache
from .affine_phase_network import AffinePhase,phase_signature,_bits,_terminal_best,_greedy_path,_emit_path
from .modular_phase_geometry import exact_minimum_t,_split
from .continuous_heisenberg import PhaseAngle as A
from .pauli_subspace_compiler import diagonal_walk
from .reconciled_full_unitary import _proxy

@dataclass(frozen=True)
class Moments:
    linear:tuple  # three bitplanes of Σ k m_i mod 8
    pair:tuple    # n rows of two bitplanes, Σ k m_i m_j mod 4
    cubic:tuple   # (i,j, vector) with i <= j, Σ odd m_i m_j m_k mod 2


def _add_planes(planes,mask,k):
    p=list(planes);carry=0
    for i,old in enumerate(p):
        cur=mask if (k>>i)&1 else 0
        p[i]=old^cur^carry;carry=(old&cur)|(old&carry)|(cur&carry)
    return tuple(p)


def _value(planes,i):return sum(((v>>i)&1)<<j for j,v in enumerate(planes))


def _coefficients(phases):
    result={}
    for mask,a in phases:
        k,rest=_split(a)
        if rest!=A():raise ValueError('intrinsic solver requires exact pi/4 phase grammar')
        if k and mask:result[mask]=(result.get(mask,0)+k)%8
    return {m:k for m,k in result.items() if k}


def _odd_tensor(odd,*,work_cap=50_000_000):
    cols={};work=0
    for m in odd:
        support=tuple(_bits(m));work+=len(support)*(len(support)+1)//2
        if work>work_cap:raise ValueError('tensor work cap')
        for j,a in enumerate(support):
            for b in support[j:]:
                k=(a,b);v=cols.get(k,0)^m
                if v:cols[k]=v
                else:cols.pop(k,None)
    return tuple((a,b,v) for (a,b),v in sorted(cols.items()))


def phase_moments(n,coeff,*,work_cap=50_000_000):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if type(work_cap) is not int or not 1<=work_cap<=100_000_000:raise ValueError('work cap')
    lin=(0,0,0);pair=[(0,0) for _ in range(n)];odd=[];work=0
    for m,k in sorted(coeff.items()):
        if type(m) is not int or not 0<m<1<<n or type(k) is not int or not 0<=k<8:raise ValueError('phase coefficient')
        if not k:continue
        lin=_add_planes(lin,m,k)
        if k%4:
            for i in _bits(m):pair[i]=_add_planes(pair[i],m,k%4)
        if k&1:odd.append(m)
    return Moments(lin,tuple(pair),_odd_tensor(odd,work_cap=work_cap))


def stream_phase_signature(n,program,*,gate_cap=1_000_000):
    """Independent affine/phase parsing without a dense Clifford tableau.

    Linear rows and affine offset are updated directly; monomial grammar and
    every wire/angle are validated. Wide emitted circuits may exceed the old
    100,000-gate whole-Clifford validation cap but are still bounded here.
    """
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if type(gate_cap) is not int or not 1<=gate_cap<=1_000_000:raise ValueError('gate cap')
    rows=[1<<i for i in range(n)];shift=0;phases={}
    def add(mask,angle):
        if type(mask) is not int or not 0<=mask<1<<n:raise ValueError('parity mask')
        a=angle if isinstance(angle,A) else A.radians(angle);m=0
        for i in _bits(mask):m^=rows[i]
        if not m:return
        if (mask&shift).bit_count()&1:a=-a
        v=phases.get(m,A())+a
        if v==A():phases.pop(m,None)
        else:phases[m]=v
    for k,row in enumerate(program):
        if k>=gate_cap or not isinstance(row,(tuple,list)) or not row:raise ValueError('stream program bound or row')
        op,*w=row
        if op=='R':
            if len(w)!=3 or type(w[0]) is not int or w[0]!=0:raise ValueError('diagonal rotation')
            add(w[1],w[2]);continue
        if op not in ('CX','CNOT','SWAP','CZ','X','Z','S','SDG'):raise ValueError('nonmonomial gate')
        if len(w)!=(2 if op in ('CX','CNOT','SWAP','CZ') else 1) or len(set(w))!=len(w) or any(type(i) is not int or not 0<=i<n for i in w):raise ValueError('monomial wires')
        if op in ('CX','CNOT'):
            a,b=w;rows[b]^=rows[a];shift^=((shift>>a)&1)<<b
        elif op=='SWAP':
            a,b=w;rows[a],rows[b]=rows[b],rows[a]
            if ((shift>>a)^(shift>>b))&1:shift^=(1<<a)|(1<<b)
        elif op=='X':shift^=1<<w[0]
        elif op=='CZ':
            a,b=w;half=A.pi(1,2);add(1<<a,half);add(1<<b,half);add((1<<a)|(1<<b),-half)
        else:add(1<<w[0],A.pi({'S':1,'SDG':-1,'Z':2}[op],2))
    return AffinePhase(tuple(rows),shift,tuple(sorted(phases.items())))

def fast_phase_certificate(signature):
    return signature.rows,signature.shift,phase_moments(len(signature.rows),_coefficients(signature.phases))


def _basis(vectors):
    piv={}
    for x in vectors:
        while x:
            p=x.bit_length()-1
            if p not in piv:piv[p]=x;break
            x^=piv[p]
    return tuple(v for _,v in sorted(piv.items(),reverse=True))


class Coordinates:
    def __init__(self,vectors):
        self.vectors=tuple(vectors);piv={}
        for i,v in enumerate(self.vectors):
            x=v;c=1<<i
            while x:
                k=x.bit_length()-1
                if k not in piv:piv[k]=(x,c);break
                a,b=piv[k];x^=a;c^=b
            else:raise ValueError('dependent basis')
        self.piv=tuple(sorted(piv.items(),reverse=True))
    def project(self,v,*,require_member=False):
        c=0
        for k,(b,w) in self.piv:
            if v>>k&1:v^=b;c^=w
        if require_member and v:raise ArithmeticError('not in tensor support')
        return c
    def lift(self,c):
        v=0
        for i in _bits(c):v^=self.vectors[i]
        return v
    @property
    def pivot_positions(self):return tuple(k for k,_ in self.piv)


def _project_coeff(coeff,coords):
    out={}
    for m,k in coeff.items():
        v=coords.project(m)
        if v:
            value=(out.get(v,0)+k)%8
            if value:out[v]=value
            else:out.pop(v,None)
    return out


def _inverse(rows):
    n=len(rows);a=list(rows);b=[1<<i for i in range(n)]
    for i in range(n):
        pivot=next((j for j in range(i,n) if a[j]>>i&1),None)
        if pivot is None:return None
        a[i],a[pivot]=a[pivot],a[i];b[i],b[pivot]=b[pivot],b[i]
        for j in range(n):
            if j!=i and a[j]>>i&1:a[j]^=a[i];b[j]^=b[i]
    if a!=[1<<i for i in range(n)]:raise ArithmeticError('GF2 inverse')
    return tuple(b)


def _columns(rows):return tuple(sum(1<<j for j,r in enumerate(rows) if r>>i&1) for i in range(len(rows)))


def _matmul(rows,cols):return tuple(sum(1<<j for j,c in enumerate(cols) if (r&c).bit_count()&1) for r in rows)


def _matvec(rows,v):return sum(1<<j for j,r in enumerate(rows) if (r&v).bit_count()&1)


def _rank_tight(odd,r,*,rank_cap=128):
    """Recover independent rank-one odd terms via Q and symmetric slices.
    Only a candidate with r terms and exact original tensor is admitted.
    """
    if r==0:return ()
    if len(odd)==r:return tuple(odd) # rank bound already attained
    if r>rank_cap:return None
    tensor=_odd_tensor(odd);lookup={(a,b):v for a,b,v in tensor}
    quad=tuple(lookup.get((i,i),0) for i in range(r));inv=_inverse(quad)
    if inv is None:return None
    cols=_columns(inv);groups=[tuple(1<<i for i in range(r))]
    for i in range(r):
        # S_i row j is the vector indexed by third tensor coordinate.
        slice_rows=tuple(lookup.get((min(i,j),max(i,j)),0) for j in range(r));op=_matmul(slice_rows,cols)
        split=[]
        for g in groups:
            values=[_matvec(op,v) for v in g]
            plus=_basis(values);minus=_basis(v^u for v,u in zip(g,values))
            if len(plus)+len(minus)!=len(g):return None
            # Both halves must stay within the current joint eigenspace.
            coord=Coordinates(g)
            try:
                for v in plus+minus:coord.project(v,require_member=True)
            except ArithmeticError:return None
            if any(_matvec(op,v)!=v for v in plus) or any(_matvec(op,v) for v in minus):return None
            if plus:split.append(plus)
            if minus:split.append(minus)
        groups=split
        if all(len(g)==1 for g in groups):break
    if len(groups)!=r or any(len(g)!=1 for g in groups):return None
    candidate=tuple(sorted(g[0] for g in groups))
    if _odd_tensor(candidate)!=tensor:return None
    return candidate


def _rank_plus_one(odd,r,*,rank_cap,peel_cap):
    """Try one odd term, then an independent rank-tight remainder.

    If the original rank-tight necessary conditions failed, r+1 is a
    certified lower bound. Any r+1 decomposition spans L, so removing one
    redundant vector leaves r independent vectors. Exhausting ALL nonzero
    latent vectors would therefore certify a further obstruction.
    """
    if r>rank_cap or not peel_cap:return None,0,False
    if len(odd)==r+1:return tuple(odd),0,False
    total=(1<<r)-1
    if total<=peel_cap:candidates=tuple(range(1,total+1))
    else:
        ordered=sorted(set(odd),key=lambda v:(v.bit_count(),v));candidates=tuple(ordered[:peel_cap])
        if len(candidates)<peel_cap:
            pool=set(candidates)
            for i,a in enumerate(ordered[:32]):
                for b in ordered[i+1:32]:
                    if a^b:pool.add(a^b)
                    if len(pool)>=peel_cap:break
                if len(pool)>=peel_cap:break
            candidates=tuple(sorted(pool,key=lambda v:(v.bit_count(),v))[:peel_cap])
    target=_odd_tensor(odd);old=set(odd);attempted=0
    for v in candidates:
        attempted+=1;remaining=tuple(sorted(old^{v}))
        # Necessary: removing one term must leave a full rank r tensor.
        t=_odd_tensor(remaining)
        if len(_basis(col for i,j,col in t))!=r:continue
        recovered=_rank_tight(remaining,r,rank_cap=rank_cap)
        if recovered is None:continue
        support=tuple(sorted(set(recovered)^{v}))
        if len(support)!=r+1 or _odd_tensor(support)!=target:raise ArithmeticError('rank plus one certificate')
        return support,attempted,False
    return None,attempted,len(candidates)==total

def _rank_plus_two(odd,r,*,rank_cap,pair_cap):
    """After exhaustive rank+1 obstruction, search two removed terms.

    Any rank+2 decomposition has r independent columns; removing the two
    others produces a rank-tight tensor. Exhaustive pair failure certifies
    rank+3. This optional extension is intentionally bounded to <=8 latent
    bits; for larger ranks it makes no additional optimality claim.
    """
    if r>8 or r>rank_cap or not pair_cap:return None,0,False
    count=(1<<r)-1;total=count*(count-1)//2;target=_odd_tensor(odd);old=set(odd)
    lookup={(i,j):v for i,j,v in target};quad=tuple(lookup.get((i,i),0) for i in range(r));attempted=0
    # Try pairs already present first, then all pairs for a conclusive bound.
    preferred=list(sorted(old));seen=set()
    def candidates():
        from itertools import combinations
        yield from combinations(preferred,2)
        yield from combinations(range(1,count+1),2)
    for a,b in candidates():
        if (a,b) in seen:continue
        seen.add((a,b))
        if attempted>=pair_cap:return None,attempted,False
        attempted+=1
        # Any rank-tight remainder must have invertible quadratic moment.
        q=tuple(v^(a if a>>i&1 else 0)^(b if b>>i&1 else 0) for i,v in enumerate(quad))
        if _inverse(q) is None:continue
        rem=tuple(sorted(old^{a,b}));tensor=_odd_tensor(rem)
        if len(_basis(col for i,j,col in tensor))!=r:continue
        found=_rank_tight(rem,r,rank_cap=rank_cap)
        if found is None:continue
        support=tuple(sorted(set(found)^{a,b}))
        if len(support)!=r+2 or _odd_tensor(support)!=target:raise ArithmeticError('rank plus two certificate')
        return support,attempted,False
    return None,attempted,len(seen)==total

def _pure_signature(n,coeff):return AffinePhase(tuple(1<<i for i in range(n)),0,tuple(sorted((m,A.pi(k,4)) for m,k in coeff.items() if k)))


def _lift_even(target,odd_coeff,n):
    """Lift an equal binary tensor into exact modulo-8 coefficients."""
    out=dict(odd_coeff);want=phase_moments(n,target);got=phase_moments(n,out)
    if want.cubic!=got.cubic:raise ArithmeticError('odd tensor mismatch')
    for i in range(n):
        for j in range(i+1,n):
            d=(_value(want.pair[i],j)-_value(got.pair[i],j))%4
            if d&1:raise ArithmeticError('odd pair difference')
            if d:
                m=(1<<i)|(1<<j);out[m]=(out.get(m,0)+d)%8
    got=phase_moments(n,out)
    for i in range(n):
        d=(_value(want.linear,i)-_value(got.linear,i))%8
        if d&1:raise ArithmeticError('odd linear difference')
        if d:out[1<<i]=(out.get(1<<i,0)+d)%8
    out={m:k for m,k in out.items() if k}
    if phase_moments(n,out)!=want:raise ArithmeticError('lift certificate')
    return out


def _clifford_residual(n,target,base):
    """S/Z/CZ representation of exact even polynomial difference."""
    a=phase_moments(n,target);b=phase_moments(n,base)
    if a.cubic!=b.cubic:raise ArithmeticError('non-Clifford residual')
    out=[]
    for i in range(n):
        d=(_value(a.linear,i)-_value(b.linear,i))%8
        if d&1:raise ArithmeticError('linear odd residual')
        if d:out.append(({2:'S',4:'Z',6:'SDG'}[d],i))
        for j in range(i+1,n):
            d=(_value(a.pair[i],j)-_value(b.pair[i],j))%4
            if d&1:raise ArithmeticError('quadratic odd residual')
            if d:out.append(('CZ',i,j))
    return tuple(out)


def _even_parity_residual(n,target,base):
    """Factor a Clifford residual's symmetric second moment over GF(2).

    Linear S parity and quadratic CZ signs determine a symmetric form M.
    A diagonal pivot subtracts vv^T, eliminating a row/column. An alternating
    pivot subtracts ab^T+ba^T = aa^T+bb^T+(a+b)(a+b)^T. S-parities realize
    these rank-one terms; remaining linear differences are exact Z phases.
    This is a constructive factorization, not a minimum CX or S bound.
    """
    a=phase_moments(n,target);b=phase_moments(n,base)
    if a.cubic!=b.cubic:raise ArithmeticError('not an even residual')
    mat=[0]*n
    for i in range(n):
        d=(_value(a.linear,i)-_value(b.linear,i))%8
        if d&1:raise ArithmeticError('odd linear')
        if (d//2)&1:mat[i]|=1<<i
        for j in range(i+1,n):
            d=(_value(a.pair[i],j)-_value(b.pair[i],j))%4
            if d&1:raise ArithmeticError('odd quadratic')
            if d:mat[i]|=1<<j;mat[j]|=1<<i
    original=tuple(mat);vectors=[]
    while any(mat):
        diag=[i for i in range(n) if mat[i]>>i&1]
        if diag:
            i=min(diag,key=lambda i:(mat[i].bit_count(),i));v=mat[i];vectors.append(v)
            for j in _bits(v):mat[j]^=v
            if mat[i]:raise ArithmeticError('diagonal pivot')
        else:
            i=min((i for i in range(n) if mat[i]),key=lambda i:(mat[i].bit_count(),i));j=min(_bits(mat[i]),key=lambda j:(mat[j].bit_count(),j));u,v=mat[j],mat[i];vectors.extend((u,v,u^v))
            for k in _bits(u):mat[k]^=v
            for k in _bits(v):mat[k]^=u
            if mat[i] or mat[j]:raise ArithmeticError('alternating pivot')
    verify=[0]*n
    for v in vectors:
        for i in _bits(v):verify[i]^=v
    if tuple(verify)!=original:raise ArithmeticError('symmetric factor certificate')
    even={}
    for v in vectors:
        even[v]=(even.get(v,0)+2)%8
    combined=dict(base)
    for m,k in even.items():combined[m]=(combined.get(m,0)+k)%8
    got=phase_moments(n,combined)
    for i in range(n):
        d=(_value(a.linear,i)-_value(got.linear,i))%8
        if d not in (0,4):raise ArithmeticError('second-moment lift linear')
        if d:even[1<<i]=(even.get(1<<i,0)+d)%8;combined[1<<i]=(combined.get(1<<i,0)+d)%8
    if phase_moments(n,combined)!=a:raise ArithmeticError('even parity residual certificate')
    return {m:k for m,k in even.items() if k},len(_basis(original))

def _chart_basis(n,coords):
    # Match each basis row to a pivot where it has a one. The pivot submatrix
    # is nonsingular, hence a perfect matching exists.
    piv=coords.pivot_positions;owner={}
    def augment(i,seen):
        for p in piv:
            if p in seen or not coords.vectors[i]>>p&1:continue
            seen.add(p)
            if p not in owner or augment(owner[p],seen):owner[p]=i;return True
        return False
    for i in range(len(coords.vectors)):
        if not augment(i,set()):raise ArithmeticError('basis pivot matching')
    loc=tuple(next(p for p,j in owner.items() if j==i) for i in range(len(coords.vectors)))
    target=[1<<i for i in range(n)]
    for i,p in enumerate(loc):target[p]=coords.vectors[i]
    return tuple(target),loc


def _embed(program,locations):
    out=[]
    for op,*w in program:
        if op=='R':
            x,z,a=w;out.append(('R',sum(1<<locations[i] for i in _bits(x)),sum(1<<locations[i] for i in _bits(z)),a))
        else:out.append((op,*(locations[i] for i in w)))
    return tuple(out)


def _linear(rows,target):
    from .blocked_linear_chart_r30 import blocked_linear_chart
    return tuple(('CX',c,t) for c,t in blocked_linear_chart(rows,target)['path'])


def intrinsic_phase_synthesis(n,program,*,state_cap=1<<22,rank_cap=128,peel_cap=64,pair_cap=0):
    """Return certified optimal T-count routes when intrinsic proof succeeds.
    The optimum is within unrestricted parity masks on these physical wires
    (no clean ancillas, not arbitrary non-diagonal Clifford+T decompositions).
    """
    if type(rank_cap) is not int or not 1<=rank_cap<=128 or type(peel_cap) is not int or not 0<=peel_cap<=4095 or type(pair_cap) is not int or not 0<=pair_cap<=32640:raise ValueError('rank/peel cap')
    if type(state_cap) is not int or not 1<=state_cap<=1<<22:raise ValueError('state cap')
    program=tuple(program);sig=stream_phase_signature(n,program);original=_coefficients(sig.phases);mom=phase_moments(n,original);odd=tuple(m for m,k in original.items() if k&1)
    basis=_basis(v for i,j,v in mom.cubic);r=len(basis);coords=Coordinates(basis);projected=_project_coeff(original,coords)
    projected_odd=tuple(m for m,k in projected.items() if k&1)
    # Independent projector replay verifies the projected decomposition in
    # physical coordinates really fixes the entire third moment tensor.
    if _odd_tensor(coords.lift(m) for m in projected_odd)!=mom.cubic:raise ArithmeticError('intrinsic projection certificate')
    support=_rank_tight(projected_odd,r,rank_cap=rank_cap);method='rank_tight';enumerated=0;peels=0;pairs=0;lower=r;exhausted=False;pair_exhausted=False
    if support is None and r<=rank_cap:lower=r+1
    if support is None and r<=6:
        exact=exact_minimum_t(_pure_signature(r,projected),state_cap=state_cap)
        if exact is not None:
            support=tuple(m for m,a in exact['signature'].phases if _split(a)[0]&1);method='intrinsic_coset';enumerated=exact['enumerated']
    if support is None and r<=rank_cap:
        support,peels,exhausted=_rank_plus_one(projected_odd,r,rank_cap=rank_cap,peel_cap=peel_cap)
        if support is not None:method='rank_plus_one'
        elif exhausted:lower=r+2
    if support is None and exhausted and pair_cap:
        support,pairs,pair_exhausted=_rank_plus_two(projected_odd,r,rank_cap=rank_cap,pair_cap=pair_cap)
        if support is not None:method='rank_plus_two'
        elif pair_exhausted:lower=r+3
    if support is None and len(projected_odd)==lower:
        support=projected_odd;method='obstruction_bound'
    if support is None:
        return {'admitted':False,'reason':'rank bound not attained and intrinsic exact search unavailable','rank_lower_bound':r,'proved_lower_bound':lower,'peel_attempts':peels,'peel_exhausted':exhausted,'pair_attempts':pairs,'pair_exhausted':pair_exhausted,'original_t':len(odd),'optimal_t':None,'options':{'original':program}}
    if method=='rank_tight' and len(support)!=r:raise ArithmeticError('rank bound mismatch')
    if method=='rank_plus_one' and len(support)!=r+1:raise ArithmeticError('rank plus one bound mismatch')
    if method=='rank_plus_two' and len(support)!=r+2:raise ArithmeticError('rank plus two bound mismatch')
    if _odd_tensor(support)!=_odd_tensor(projected_odd):raise ArithmeticError('latent syndrome mismatch')
    # For rank-tight decomposition, choose the recovered rank-one directions
    # themselves as chart rows. Every T becomes a local phase in this basis.
    physical_support=tuple(coords.lift(m) for m in support)
    if method=='rank_tight':coords=Coordinates(physical_support);projected=_project_coeff(original,coords);support=tuple(1<<i for i in range(r))
    odd_coeff={m:projected.get(m,1) if projected.get(m,1)&1 else 1 for m in support}
    latent_coeff=_lift_even(projected,odd_coeff,r) if r else {}
    projected_physical={coords.lift(m):k for m,k in projected.items()}
    physical_residual=_clifford_residual(n,original,projected_physical)
    latent_residual=_clifford_residual(r,projected,odd_coeff) if r else ()
    # Matrix chart -> optimized local phase circuit -> actual required output
    # map. The original affine offset is applied only once at the end.
    chart_rows,loc=_chart_basis(n,coords);identity=tuple(1<<i for i in range(n));out={}
    if r:
        odd_sig=_pure_signature(r,odd_coeff)
        if r<=24:
            core=min((_emit_path(odd_sig,_greedy_path(odd_sig,k)) for k in ('near','target','coverage')),key=lambda p:_proxy(p,'cx'))
        else:core=diagonal_walk(tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(odd_coeff.items())))
        latent=tuple(latent_residual)+tuple(core)
    else:latent=()
    tail=tuple(('X',i) for i in _bits(sig.shift));lifted={coords.lift(m):k for m,k in latent_coeff.items()}
    even,quadratic_rank=_even_parity_residual(n,original,projected_physical)
    even_walk=diagonal_walk(tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(even.items())))
    joined=dict(lifted)
    for m,k in even.items():joined[m]=(joined.get(m,0)+k)%8
    direct_walk=diagonal_walk(tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(lifted.items())))
    joined_walk=diagonal_walk(tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(joined.items()) if k))
    from .blocked_linear_chart_r30 import linear_chart_candidates,_depth
    def linear_options(rows,target):
        paths=linear_chart_candidates(rows,target);legacy={k:v for k,v in paths.items() if not k.endswith(('_balanced','_parallel'))}
        count=min(paths.values(),key=lambda p:(len(p),_depth(p,n)))
        depth=min(paths.values(),key=lambda p:(_depth(p,n),len(p)))
        old=min(legacy.values(),key=lambda p:(len(p),_depth(p,n)))
        return {k:tuple(('CX',c,t) for c,t in v) for k,v in (('count',count),('depth',depth),('legacy',old),('scalar',paths['scalar']))}
    entry=linear_options(identity,chart_rows);exit=linear_options(chart_rows,sig.rows);direct=linear_options(identity,sig.rows);middle=_embed(latent,loc)
    seen=set()
    for mode in ('count','depth','legacy','scalar'):
        ending='' if mode=='count' else '_'+mode
        candidates={
            'chart'+ending:physical_residual+entry[mode]+middle+exit[mode]+tail,
            'direct'+ending:physical_residual+direct_walk+direct[mode]+tail,
            'quadratic_chart'+ending:even_walk+entry[mode]+middle+exit[mode]+tail,
            'quadratic_direct'+ending:joined_walk+direct[mode]+tail}
        for k,v in candidates.items():
            if mode=='count' or v not in seen:out[k]=v;seen.add(v)
    certificate=fast_phase_certificate(sig)
    for p in out.values():
        if fast_phase_certificate(stream_phase_signature(n,p))!=certificate:raise ArithmeticError('emitted moment certificate')
        if sum(_split(row[3])[0]&1 for row in p if row[0]=='R')!=len(support):raise ArithmeticError('emitted odd-count certificate')
    return {'admitted':True,'method':method,'rank_lower_bound':r,'proved_lower_bound':len(support),'original_t':len(odd),'optimal_t':len(support),'enumerated':enumerated,'peel_attempts':peels,'peel_exhausted':exhausted,'pair_attempts':pairs,'pair_exhausted':pair_exhausted,'basis':coords.vectors,'physical_support':physical_support,'options':out,'physical_residual_gates':len(physical_residual),'latent_residual_gates':len(latent_residual),'physical_quadratic_rank':quadratic_rank,'physical_even_parities':len(even)}


def hybrid_fast_certificate(signature):
    """Keep exact arbitrary-angle residual dictionary separate from mod-8 moments."""
    coeff={};residual=[]
    for mask,a in signature.phases:
        k,rest=_split(a)
        if k:coeff[mask]=k
        if rest!=A():residual.append((mask,rest))
    return signature.rows,signature.shift,phase_moments(len(signature.rows),coeff),tuple(residual)


def intrinsic_hybrid_synthesis(n,program,*,state_cap=1<<22,rank_cap=128):
    """Optimize the exact pi/4 part, keeping all other angles unchanged.
    `optimal_t` is for the separated modular component, not a T synthesis
    bound for the arbitrary-angle component or their joint approximation.
    """
    program=tuple(program);sig=stream_phase_signature(n,program);coeff={};res=[]
    for m,a in sig.phases:
        k,rest=_split(a)
        if k:coeff[m]=k
        if rest!=A():res.append(('R',0,m,rest))
    if not res:return intrinsic_phase_synthesis(n,program,state_cap=state_cap,rank_cap=rank_cap)
    # Any residual diagonal phase commutes with the modular part. Realize it
    # first in the original coordinates and optimize the complete modular
    # part plus terminal affine map; no approximate angle recognition.
    p=tuple(('R',0,m,A.pi(k,4)) for m,k in coeff.items())+_linear(tuple(1<<j for j in range(n)),sig.rows)+tuple(('X',j) for j in _bits(sig.shift))
    r=intrinsic_phase_synthesis(n,p,state_cap=state_cap,rank_cap=rank_cap)
    if not r['admitted']:return {**r,'options':{'original':program},'residual_rotations':len(res),'scope':'modular component only'}
    prefix=diagonal_walk(res);options={k:prefix+v for k,v in r['options'].items()}
    target=hybrid_fast_certificate(sig)
    for v in options.values():
        if hybrid_fast_certificate(stream_phase_signature(n,v))!=target:raise ArithmeticError('hybrid modular certificate')
    return {**r,'options':options,'residual_rotations':len(res),'scope':'modular component only'}
