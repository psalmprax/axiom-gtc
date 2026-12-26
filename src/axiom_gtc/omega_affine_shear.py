"""Global affine-normalized quadratic shears, with arbitrary target data.

Conjugate each reversible nonlinear update back through the surrounding
affine network. Accept only if every control form annihilates the image of
every target direction: normalized transvections then commute. Select a
basis splitting target span from invariant controls and independently
certify the final circuit. The cost metric charges all synthesized CCX.
"""
from .omega_chart_compiler import gate,cost
from .omega_virtual_coordinate import Unsupported,mul,ids
from .omega_quadratic_decoder import synthesize_decoder

def g(o,*q):return o,tuple(q),None,None

def insert(basis,v):
    while v:
        h=v.bit_length()-1
        if h not in basis:basis[h]=v;return True
        v^=basis[h]
    return False

def inverse(rows,n):
    r=list(rows);inv=[1<<i for i in range(n)]
    for i in range(n):
        j=next((j for j in range(i,n) if r[j]>>i&1),None)
        if j is None:raise Unsupported('singular affine basis')
        r[i],r[j]=r[j],r[i];inv[i],inv[j]=inv[j],inv[i]
        for j in range(n):
            if j!=i and r[j]>>i&1:r[j]^=r[i];inv[j]^=inv[i]
    return inv

def linear_ops(rows,n):
    r=list(rows);out=[]
    for i in range(n):
        j=next((j for j in range(i,n) if r[j]>>i&1),None)
        if j is None:raise Unsupported('singular linear synthesis')
        if j!=i:r[i],r[j]=r[j],r[i];out.append(g('SWAP',i,j))
        for j in range(n):
            if j!=i and r[j]>>i&1:r[j]^=r[i];out.append(g('CX',i,j))
    return out[::-1]

def affine_form(r,c):
    return frozenset([1<<j for j in ids(r)]+([0] if c else []))

def normalize(ops):
    wires=list(dict.fromkeys(q for _,qs,_,_ in ops for q in qs));loc={q:i for i,q in enumerate(wires)}
    return wires,[(o,tuple(loc[q] for q in qs),b,h) for o,qs,b,h in ops]

def remap(ops,wires):
    return [(o,tuple(wires[q] for q in qs),b,h) for o,qs,b,h in ops]

def discover(n,ops,*,max_rounds=1):
    if not 1<=n<=96:raise Unsupported('local width cap')
    A=[1<<j for j in range(n)];D=A.copy();const=[0]*n
    affine=[];terms=[];ds=[];forms=[]
    for raw in ops:
        o,q,b,h=gate(raw,n)
        if b is not None or h is not None or o not in ('X','CX','SWAP','CCX'):raise Unsupported('non-affine-shear gate')
        if o=='X':const[q[0]]^=1;affine.append(raw)
        elif o=='CX':
            a,t=q;A[t]^=A[a];const[t]^=const[a];D[a]^=D[t];affine.append(raw)
        elif o=='SWAP':
            a,t=q;A[a],A[t]=A[t],A[a];const[a],const[t]=const[t],const[a];D[a],D[t]=D[t],D[a];affine.append(raw)
        else:
            a,b,t=q;d=D[t];ab=(A[a],A[b])
            if any((f&v).bit_count()%2 for f in ab for v in ds) or any((f&d).bit_count()%2 for f in forms):raise Unsupported('noncommuting normalized directions')
            terms.append((d,A[a],const[a],A[b],const[b]));ds.append(d);forms.extend(ab)
    if len(terms)<2:raise Unsupported('fewer than two nonlinear updates')
    basis={};directions=[]
    for d in ds:
        if insert(basis,d):directions.append(d)
    complement=[]
    for j in range(n):
        if insert(basis,1<<j):complement.append(1<<j)
    B=complement+directions;k=len(complement)
    assert len(B)==n
    Br=[sum((1<<j) for j,v in enumerate(B) if v>>i&1) for i in range(n)]
    Bi=inverse(Br,n);enc=linear_ops(Bi,n)
    def covector(f):return sum(1<<j for j,v in enumerate(B) if (f&v).bit_count()%2)
    def vector(v):return sum(1<<j for j,f in enumerate(Bi) if (f&v).bit_count()%2)
    p={j:frozenset() for j in range(k,n)}
    for d,a,ac,b,bc in terms:
        a,b=covector(a),covector(b);v=vector(d)
        if (a|b)>>k or v&((1<<k)-1):raise RuntimeError('invalid shear basis')
        m=mul(affine_form(a,ac),affine_form(b,bc),4096)
        for t in ids(v):p[t]^=m
    dec=synthesize_decoder(p,max_rounds=max_rounds,zero_targets=False)
    cand=enc+dec['operations']+enc[::-1]+affine
    if cost(cand)>=len(terms):raise Unsupported('no costed improvement')
    return {'operations':cand,'width':n,'control_dimension':k,'target_rank':len(directions),'source_costed':len(terms),'candidate_costed':cost(cand),'shear_basis_changes':dec['basis_changes']}
