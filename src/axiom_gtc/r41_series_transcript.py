"""In-place reciprocal of a truncated series and a one-bank C-fraction transcript.

For S=c*U with c!=0, represent U as product (1+a_k z^k), k=1..N-1.
Store b_k=c*a_k in the original kth coefficient slot. Extraction divides
the suffix by its next factor using ascending triangular multiply-XORs,
keeping b_k and treating the eliminated residual coefficient as zero.
Reconstruction visits factors in reverse and multiplies each by its
inverse using ascending triangular updates. It returns c²/S, keeping c.
Each update is bijective with unchanged controls; overall F is involutive.
For c=1, operations are distinct-word GF multiplication-XOR and square-XOR:
no extra field-word storage in the abstract exact monomial gate model.
Nonunit c requires an explicit scalar inverse/a_k computation.

Conditional F on every nonzero suffix, forward index order, maps arbitrary
series to a continued fraction transcript in the same bank. Reverse index
order inverts it. Zero suffix starts are skipped. The final sequence of
nonzero locations encodes gap degrees, and a root value+Wronskian evaluator
uses only three projective accumulator words at the semantic arithmetic
level, not a fully lowered quantum circuit.
"""
from functools import lru_cache
from .omega_tower_field import MOD,mul as bitmul

class Field:
    def __init__(self,d):
        if d not in MOD:raise ValueError('degree')
        self.d=d;self.size=1<<d;self.order=self.size-1
        for primitive in range(2,self.size):
            anti=[1]
            for _ in range(self.order-1):
                q=bitmul(anti[-1],primitive,d)
                if q==1:break
                anti.append(q)
            if len(anti)==self.order:break
        else:raise ArithmeticError('primitive element')
        self.primitive=primitive;self.anti=tuple(anti+anti);logs=[-1]*self.size
        for i,v in enumerate(anti):logs[v]=i
        self.logs=tuple(logs)
    def mul(self,a,b):return self.anti[self.logs[a]+self.logs[b]] if a and b else 0
    def inv(self,x):return self.anti[self.order-self.logs[x]] if x else 0
    def power(self,a,k):
        if not k:return 1
        return self.anti[(self.logs[a]*k)%self.order] if a else 0
    def square(self,a):return self.mul(a,a)

def _check(values,f):
    if any(type(x) is not int or not 0<=x<f.size for x in values):raise ValueError('field words')

def reciprocal_reference(a,f):
    """Independent coefficient recurrence for S*T=c² (mod z^N)."""
    if not a or not a[0]:raise ValueError('nonunit series')
    c=a[0];ci=f.inv(c);t=[c]
    for k in range(1,len(a)):
        v=0
        for i in range(1,k+1):v^=f.mul(a[i],t[k-i])
        t.append(f.mul(v,ci))
    return t

def unit_reciprocal_plan(n):
    """Elementary distinct-word GF multiply-XOR or square-XOR, c=1.
    No allocation. The fixed plan is independent of coefficient values."""
    if type(n) is not int or not 1<=n<=256:raise ValueError('series length')
    ops=[]
    for k in range(1,n):
        for j in range(2*k+1,n):ops.append(('MUL_XOR',k,j-k,j))
    for k in range(n-1,0,-1):
        if 2*k<n:ops.append(('SQR_XOR',k,2*k))
        for j in range(2*k+1,n):ops.append(('MUL_XOR',k,j-k,j))
    return tuple(ops)

def execute_unit_plan(a,f,plan=None):
    if not a or a[0]!=1:raise ValueError('unit constant')
    _check(a,f);p=unit_reciprocal_plan(len(a)) if plan is None else plan
    for op,*q in p:
        if op=='MUL_XOR':
            i,j,t=q
            if len(set(q))!=3 or not all(0<=x<len(a) for x in q):raise ValueError('aliased multiplication')
            a[t]^=f.mul(a[i],a[j])
        elif op=='SQR_XOR':
            i,t=q
            if i==t or not all(0<=x<len(a) for x in q):raise ValueError('aliased square')
            a[t]^=f.square(a[i])
        else:raise ValueError('operation')
    return a

def scaled_reciprocal_inplace(a,start,f,stats=None):
    c=a[start];n=len(a)-start
    if not c:raise ValueError('nonunit suffix')
    ci=f.inv(c);count=0
    for k in range(1,n):
        b=a[start+k]
        if b:
            z=f.mul(ci,b);count+=1
            for j in range(2*k+1,n):a[start+j]^=f.mul(z,a[start+j-k]);count+=1
    for k in range(n-1,0,-1):
        b=a[start+k]
        if b:
            z=f.mul(ci,b);count+=1
            if 2*k<n:a[start+2*k]^=f.mul(z,b);count+=1
            for j in range(2*k+1,n):a[start+j]^=f.mul(z,a[start+j-k]);count+=1
    if stats is not None:stats['host_field_products']=stats.get('host_field_products',0)+count;stats['suffixes']=stats.get('suffixes',0)+1
    return a

def encode_inplace(a,f,stats=None):
    _check(a,f)
    for i in range(len(a)):
        if a[i]:scaled_reciprocal_inplace(a,i,f,stats)
    return a

def decode_inplace(a,f,stats=None):
    _check(a,f)
    for i in range(len(a)-1,-1,-1):
        if a[i]:scaled_reciprocal_inplace(a,i,f,stats)
    return a

def _trim(p):
    p=list(p)
    while len(p)>1 and not p[-1]:p.pop()
    return p

def _add(a,b):
    return _trim([(a[i] if i<len(a) else 0)^(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))])

def rational_polynomials(transcript,f):
    """Diagnostic reference, allocates polynomial lists. Not low-space path."""
    stages=[(i,x) for i,x in enumerate(transcript) if x]
    if not stages:return [0],[1]
    j,c=stages[-1];p,q=[c],[1]
    for i,c in stages[-2::-1]:
        d=j-i;p,q=[f.mul(f.square(c),v) for v in q],_add([f.mul(c,v) for v in q],[0]*d+p);j=i
    return _trim([0]*j+p),_trim(q)

def projective_at(transcript,z,f):
    """P(z), Q(z), W=P'Q+PQ' evaluated from scalar stage transcript."""
    stages=[(i,x) for i,x in enumerate(transcript) if x]
    if not stages:return 0,1,0
    j,c=stages[-1];p,q,w=c,1,0
    for i,c in stages[-2::-1]:
        d=j-i;c2=f.square(c);zpow=f.power(z,d)
        wn=f.mul(f.mul(c2,zpow),w)
        if d&1:wn^=f.mul(f.mul(c2,f.power(z,d-1)),f.mul(p,q))
        p,q,w=f.mul(c2,q),f.mul(zpow,p)^f.mul(c,q),wn;j=i
    if j:
        wn=f.mul(f.power(z,j),w)
        if j&1:wn^=f.mul(f.power(z,j-1),f.mul(p,q))
        p=f.mul(f.power(z,j),p);w=wn
    return p,q,w

def error_value_at(transcript,z,f):
    p,q,w=projective_at(transcript,z,f)
    if q:return 0
    if not w:raise ValueError('singular root')
    return f.mul(f.square(p),f.inv(w))

def evaluate_many(transcript,zs,f):
    """Vectorized reference for testing all roots; not low-memory claim."""
    import numpy as np
    z=np.asarray(zs,dtype=np.int64);anti=np.asarray(f.anti,dtype=np.int64);log=np.asarray(f.logs,dtype=np.int64)
    def m(a,b):
        aa=np.asarray(a,dtype=np.int64);bb=np.asarray(b,dtype=np.int64)
        return np.where((aa!=0)&(bb!=0),anti[np.maximum(log[aa],0)+np.maximum(log[bb],0)],0)
    def pow(e):return anti[(log[z]*e)%f.order]
    stages=[(i,x) for i,x in enumerate(transcript) if x]
    if not stages:return np.zeros_like(z),np.ones_like(z),np.zeros_like(z)
    j,c=stages[-1];p=np.full_like(z,c);q=np.ones_like(z);w=np.zeros_like(z)
    for i,c in stages[-2::-1]:
        d=j-i;c2=f.square(c);zp=pow(d);wn=m(m(c2,zp),w)
        if d&1:wn^=m(m(c2,pow(d-1)),m(p,q))
        p,q,w=m(c2,q),m(zp,p)^m(c,q),wn;j=i
    if j:
        wn=m(pow(j),w)
        if j&1:wn^=m(pow(j-1),m(p,q))
        p=m(pow(j),p);w=wn
    return p,q,w

# Full quotient blocks fix the degree defect of the constant-only pilot.
# Treat f(x)=x^-1 S(x^-1), extract all polynomial terms of c²/f.
def quotient_encode_inplace(a,f,stats=None):
    """One bank. Prefix zeros + complete quotient block consume 2*d words."""
    _check(a,f);m=0
    while m<len(a):
        j=next((k for k in range(m,len(a)) if a[k]),len(a))
        if j==len(a):break
        d=j-m+1;scaled_reciprocal_inplace(a,j,f,stats)
        m=min(len(a),m+2*d)
    return a

def quotient_blocks(transcript):
    m=0;out=[]
    while m<len(transcript):
        j=next((k for k in range(m,len(transcript)) if transcript[k]),len(transcript))
        if j==len(transcript):break
        d=j-m+1;end=min(len(transcript),m+2*d)
        # coeff from leading x^d downwards; missing words are not certified
        # complete quotient (on arbitrary truncated input only).
        out.append((j,d,tuple(transcript[j:end]),end-j==d+1))
        m=end
    return tuple(out)

def quotient_decode_inplace(a,f,stats=None):
    _check(a,f);blocks=quotient_blocks(a)
    for j,d,coeff,complete in reversed(blocks):scaled_reciprocal_inplace(a,j,f,stats)
    return a

def _mulpoly(a,b,f):
    out=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y:out[i+j]^=f.mul(x,y)
    return _trim(out)

def quotient_rational(transcript,f):
    """Diagnostic proper rational f(x)=P(x)/Q(x) from complete quotient."""
    blocks=quotient_blocks(transcript);p,q=[0],[1]
    for j,d,coeff,complete in reversed(blocks):
        if not complete:raise ValueError('truncated quotient')
        c=coeff[0];A=list(reversed(coeff))
        p,q=[f.mul(f.square(c),v) for v in q],_add(_mulpoly(A,q,f),p)
    return _trim(p),_trim(q)

def _poly_at(coeff,x,f):
    value=der=0
    for a in coeff:der=f.mul(der,x)^value;value=f.mul(value,x)^a
    return value,der

def quotient_projective_at(transcript,x,f):
    """Three-word semantic accumulator P,Q,W for f(x), no polynomial arrays."""
    p,q,w=0,1,0
    for j,d,coeff,complete in reversed(quotient_blocks(transcript)):
        if not complete:raise ValueError('truncated quotient')
        c2=f.square(coeff[0]);av,ad=_poly_at(coeff,x,f)
        # M=[[0,c²],[1,A(x)]]; det=c². W_new=c²*(W+A' Q²).
        w=f.mul(c2,w^f.mul(ad,f.square(q)))
        p,q=f.mul(c2,q),p^f.mul(av,q)
    return p,q,w

def quotient_error_value_at(transcript,x,f):
    # f(x)=sum e*alpha/(x+alpha), residue at alpha = e*alpha.
    p,q,w=quotient_projective_at(transcript,x,f)
    if q:return 0
    if not w or not x:raise ValueError('singular root')
    return f.mul(f.mul(f.square(p),f.inv(w)),f.inv(x))

def quotient_evaluate_many(transcript,xs,f):
    """Vectorized test oracle across candidate roots, not low-memory timing."""
    import numpy as np
    x=np.asarray(xs,dtype=np.int64);anti=np.asarray(f.anti,dtype=np.int64);log=np.asarray(f.logs,dtype=np.int64)
    def m(a,b):
        aa=np.asarray(a,dtype=np.int64);bb=np.asarray(b,dtype=np.int64)
        return np.where((aa!=0)&(bb!=0),anti[np.maximum(log[aa],0)+np.maximum(log[bb],0)],0)
    p=np.zeros_like(x);q=np.ones_like(x);w=np.zeros_like(x)
    for j,d,coeff,complete in reversed(quotient_blocks(transcript)):
        if not complete:raise ValueError('truncated quotient')
        av=np.zeros_like(x);ad=np.zeros_like(x)
        for a in coeff:ad=m(ad,x)^av;av=m(av,x)^a
        c2=f.square(coeff[0]);w=m(c2,w^m(ad,m(q,q)));p,q=m(c2,q),p^m(av,q)
    return p,q,w

def fixed_generic_encode_inplace(a,f,stats=None):
    """Fixed even-index schedule; exact transcript only for d=1 blocks."""
    _check(a,f)
    for i in range(0,len(a),2):
        if a[i]:scaled_reciprocal_inplace(a,i,f,stats)
    return a
def fixed_generic_decode_inplace(a,f,stats=None):
    _check(a,f)
    for i in reversed(range(0,len(a),2)):
        if a[i]:scaled_reciprocal_inplace(a,i,f,stats)
    return a
