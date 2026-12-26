"""Synthesize nonlinear signed permutations, discovering free phase placements."""
from collections import deque
from itertools import combinations
from functools import lru_cache
from .gf2_quadratic import decompose
from .omega_affine_compiler import gaussian

VALUE={'X','CX','CCX','SWAP'}
def value_step(x,g):
    op,*q=g
    if op=='SWAP':return x^((1<<q[0])|(1<<q[1])) if (x>>q[0]^x>>q[1])&1 else x
    if op not in VALUE:raise ValueError(op)
    return x^(1<<q[-1]) if all(x>>v&1 for v in q[:-1]) else x

def phase_anf(ps,n):
    return sum(int(sum((x&m)==m for m in ps)%2)<<x for x in range(1<<n))

def direct_phase(poly,n):
    if any(m.bit_count()>3 for m in poly):return None
    return tuple(({0:'NEG',1:'Z',2:'CZ',3:'CCZ'}[m.bit_count()],*(i for i in range(n) if m>>i&1)) for m in poly)

@lru_cache(maxsize=8192)
def phase_path(n,path,target):
    """Exact minimum (CCZ, phase gate count) along a *fixed* value path.
    Every free phase mask available at every intermediate permutation is considered.
    """
    if n>3:raise ValueError("phase search width")
    p=tuple(range(1<<n));opts={}
    if not target:return path
    for pos in range(len(path)+1):
        for k in range(n+1):
            for q in combinations(range(n),k):
                if k>3:continue
                mask=sum(int(all(y>>i&1 for i in q))<<x for x,y in enumerate(p))
                if mask:
                    w=int(k==3);g=({0:'NEG',1:'Z',2:'CZ',3:'CCZ'}[k],*q)
                    if mask not in opts or (w,pos,g)<opts[mask]:opts[mask]=(w,pos,g)
        if pos<len(path):p=tuple(value_step(y,path[pos]) for y in p)
    # First search free subgroup; if target is not in it, one CCZ suffices
    # because all Boolean functions on <=3 bits have at most one cubic monomial.
    free=[(m,r) for m,r in sorted(opts.items()) if r[0]==0]
    prev={0:None};queue=deque([0])
    while queue:
        s=queue.popleft()
        for m,r in free:
            t=s^m
            if t not in prev:prev[t]=(s,r);queue.append(t)
    def back(x):
        a=[]
        while x:
            x,r=prev[x];a.append(r)
        return a
    if target in prev:chosen=back(target)
    else:
        choices=[back(target^m)+[r] for m,r in opts.items() if r[0] and target^m in prev]
        if not choices:raise ValueError("phase space incomplete")
        chosen=min(choices,key=lambda a:(len(a),sorted(a)))
    by={}
    for _,pos,g in chosen:by.setdefault(pos,[]).append(g)
    result=[]
    for i in range(len(path)+1):
        result.extend(sorted(by.get(i,())))
        if i<len(path):result.append(path[i])
    return tuple(result)

def single_target(claim,n):
    """A discovered quadratic shear: exact rank/2 Toffolis within rank model."""
    rows=claim['outputs'];changes=[i for i,r in enumerate(rows) if r!=(1<<i,)]
    if len(changes)!=1:return None
    t=changes[0];poly=set(rows[t])^{1<<t}
    if any(m>>t&1 or m.bit_count()>2 for m in poly):return None
    factors,linear,_=decompose(poly,n);out=[]
    for a,b in factors:
        # Find two independent controls as leading coordinates; conjugate
        # through an invertible linear change on controls, leave target fixed.
        for i,j in [(i,j) for i in range(n) for j in range(n) if i!=j and i!=t and j!=t]:
            frame=[1<<k for k in range(n)];frame[i]=a;frame[j]=b
            try:path=gaussian(frame)
            except ValueError:continue
            if any(t in g for g in path):continue
            out.extend(('CX',*g) for g in path);out.append(('CCX',i,j,t))
            out.extend(('CX',*g) for g in reversed(path));break
        else:return None
    for m in linear:
        if m==0:out.append(('X',t))
        else:out.append(('CX',m.bit_length()-1,t))
    ph=direct_phase(claim['phase'],n)
    return None if ph is None else ph+tuple(out)

def affine_product(claim,n):
    """Discover one nonlinear product in arbitrary invertible affine frames.
    The degree-two output tensor must have a single nonzero output direction
    and a rank-two alternating control form. No clean ancillas are assumed.
    """
    polys=claim['outputs'];quadratics=[frozenset(m for m in r if m.bit_count()==2) for r in polys]
    if any(m.bit_count()>2 for r in polys for m in r):return None
    nonzero={q for q in quadratics if q}
    if len(nonzero)!=1:return None
    p=next(iter(nonzero));factors,linear,_=decompose(p,n)
    if len(factors)!=1:return None
    a,b=factors[0];v=sum(int(bool(q))<<i for i,q in enumerate(quadratics))
    rows=[];offset=0
    for i,r in enumerate(polys):
        l=set(m for m in r if m.bit_count()<2)
        if v>>i&1:l^=set(linear)
        rows.append(sum(l-{0}))
        if 0 in l:offset|=1<<i
    def parity(x):return x.bit_count()%2
    try:outpath=gaussian(rows)
    except ValueError:return None
    w=next((x for x in range(1,1<<n) if sum(parity(r&x)<<i for i,r in enumerate(rows))==v),None)
    if w is None or parity(a&w) or parity(b&w):return None
    # In a transformed basis, the product controls are wires 0 and 1
    # and adding the output direction changes only wire n-1.
    frame=[a,b];span={0,a,b,a^b}
    for r in sorted(range(1,1<<n),key=lambda x:(x.bit_count(),x)):
        if len(frame)==n-1:break
        if not parity(r&w) and r not in span:
            frame.append(r);span|={x^r for x in span}
    last=next((r for r in range(1,1<<n) if parity(r&w)),None)
    if len(frame)!=n-1 or last is None:return None
    frame.append(last)
    pre=gaussian(frame);ph=direct_phase(claim['phase'],n)
    if ph is None:return None
    # The final map A F^-1 is directly synthesized, not as two circuits.
    # Compose rows in the transformed coordinates using brute-force inverse.
    inv=[next(x for x in range(1<<n) if sum(parity(r&x)<<i for i,r in enumerate(frame))==1<<j) for j in range(n)]
    final=[sum(parity(r&x)<<j for j,x in enumerate(inv)) for r in rows]
    return ph+tuple(('CX',*g) for g in pre)+(('CCX',0,1,n-1),)+tuple(('CX',*g) for g in gaussian(final))+tuple(('X',i) for i in range(n) if offset>>i&1)
