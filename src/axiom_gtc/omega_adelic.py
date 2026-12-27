"""Experimental finite arithmetic representation and tensor order proposals."""
from math import gcd
from fractions import Fraction

def elimination_order(count,scopes):
    """Min-fill via current factor supports, deterministic bounded heuristic."""
    graph=[set() for _ in range(count)]
    for s in scopes:
        for i in s:graph[i].update(set(s)-{i})
    active=set(range(count));order=[]
    while active:
        def key(v):
            a=graph[v];return (len(a),sum(b not in graph[c] for c in a for b in a if b>c),v)
        v=min(active,key=key);a=graph[v].copy()
        for x in a:graph[x]=(graph[x]|a)-{x,v}
        active.remove(v);order.append(v)
    return order

def factor_integer(x):
    x=abs(x);out={};p=2
    if not x or x>10**12:raise ValueError('bounded factorization')
    while p*p<=x:
        while x%p==0:out[p]=out.get(p,0)+1;x//=p
        p+=1 if p==2 else 2
    if x>1:out[x]=out.get(x,0)+1
    return out

def rational_places(a,b):
    if type(a) is not int or type(b) is not int or not a or not b:raise ValueError('nonzero rational')
    x=Fraction(a,b);n=factor_integer(x.numerator);d=factor_integer(x.denominator)
    return {p:n.get(p,0)-d.get(p,0) for p in n.keys()|d.keys()}

def witt_ghost(coords,p):
    return [sum(p**i*coords[i]**(p**(k-i)) for i in range(k+1)) for k in range(len(coords))]

def witt_combine(a,b,p,op):
    if p not in (2,3,5) or not 1<=len(a)==len(b)<=4 or any(type(x) is not int or abs(x)>64 for x in (*a,*b)) or op not in ('add','mul'):raise ValueError('Witt bounds')
    aa=witt_ghost(a,p);bb=witt_ghost(b,p);out=[]
    for k,(x,y) in enumerate(zip(aa,bb)):
        r=(x+y if op=='add' else x*y)-sum(p**i*out[i]**(p**(k-i)) for i in range(k))
        z,rem=divmod(r,p**k)
        if rem:raise ValueError('nonintegral ghost inverse')
        out.append(z)
    return out

def gf_mul(a,b,p):
    z=0;n=p.bit_length()-1
    while b:
        if b&1:z^=a
        b>>=1;a<<=1
        if a>>n:a^=p
    return z
def apply(cols,x):
    r=0
    for i,c in enumerate(cols):
        if x>>i&1:r^=c
    return r
def cnot_lower(cols):
    n=len(cols);rows=[sum(((cols[j]>>i)&1)<<j for j in range(n)) for i in range(n)];ops=[]
    for i in range(n):
        k=next((k for k in range(i,n) if rows[k]>>i&1),None)
        if k is None:raise ValueError('singular basis')
        if k!=i:
            rows[i],rows[k]=rows[k],rows[i];ops.extend([(i,k),(k,i),(i,k)])
        for k in range(n):
            if k!=i and rows[k]>>i&1:rows[k]^=rows[i];ops.append((i,k))
    return ops[::-1]
def normal_basis_candidates(p,limit=4096):
    n=p.bit_length()-1
    for a in range(1,min(1<<n,limit)):
        cs=[a]
        for _ in range(n-1):cs.append(gf_mul(cs[-1],cs[-1],p))
        try:conv=cnot_lower(cs)
        except ValueError:continue
        yield {'generator':a,'columns':cs,'from_normal':conv,'to_normal':list(reversed(conv))}

def optimize_square_chain(p,exponents,limit=4096):
    n=p.bit_length()-1;poly=[]
    for k in exponents:
        cs=[1<<i for i in range(n)]
        for _ in range(k%n):cs=[gf_mul(x,x,p) for x in cs]
        poly.extend(cnot_lower(cs))
    # Pure consecutive squaring can be fused to one Frobenius power. Compare
    # against that strong baseline as well as independently lowered stages.
    cs=[1<<i for i in range(n)]
    for _ in range(sum(exponents)%n):cs=[gf_mul(x,x,p) for x in cs]
    fused=cnot_lower(cs)
    opts=list(normal_basis_candidates(p,limit))
    if not opts:raise ValueError('no normal basis')
    best=min(opts,key=lambda x:len(x['from_normal']))
    return {'polynomial':p,'exponents':exponents,'poly_stages':poly,'poly_fused':fused,'normal':best,'cycle_shift':sum(exponents)%n,'normal_candidates':len(opts)}

def optimize_frobenius_multiply(p,k):
    """Polynomial-coordinate output and inputs; absorb Frobenius premap into
    each existing tower multiplier left linear form (no new nonlinear rank).
    Compare explicit compute/restore square map and normal-basis rotate.
    """
    from .omega_actual_tower import polynomial_tensor
    n=p.bit_length()-1
    if n!=12 or not 0<=k<n:raise ValueError('bounded GF12 case')
    terms=polynomial_tensor(p,3);cs=[1<<i for i in range(n)]
    for _ in range(k):cs=[gf_mul(x,x,p) for x in cs]
    fused=[(sum(((a&x).bit_count()&1)<<i for i,x in enumerate(cs)),b,c) for a,b,c in terms]
    def cost(ts):return sum(2*(a.bit_count()+b.bit_count()+c.bit_count()-3) for a,b,c in ts)
    sq=optimize_square_chain(p,[k])
    return {'polynomial':p,'power':k,'baseline_terms':terms,'fused_terms':fused,'squaring':sq,'baseline_cnot':cost(terms)+2*len(sq['poly_fused']),'fused_cnot':cost(fused),'normal_explicit_cnot':cost(terms)+4*len(sq['normal']['from_normal']),'ccx':len(terms)}

def gauss_basis(a,b):
    if len(a)!=len(b) or not 2<=len(a)<=8 or any(type(x) is not int or abs(x)>10**6 for x in (*a,*b)):raise ValueError('basis bounds')
    a=list(a);b=list(b);u=[1,0];v=[0,1]
    dot=lambda a,b:sum(x*y for x,y in zip(a,b))
    for _ in range(128):
        if not dot(a,a) or not dot(b,b):raise ValueError('dependent lattice')
        if dot(b,b)<dot(a,a):a,b=b,a;u,v=v,u
        q=round(Fraction(dot(a,b),dot(a,a)))
        if not q:return {'basis':[a,b],'transform':[u,v]}
        b=[y-q*x for x,y in zip(a,b)];v=[y-q*x for x,y in zip(u,v)]
    raise ValueError('basis budget')
