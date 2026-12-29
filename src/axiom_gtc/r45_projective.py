"""Independent extension-node rational interpolation experiment.

The projective Thiele chart is known from the public DQI construction
(Syed Asad Ali / Matt Liston lineage). This implementation derives a
separate arithmetic emitter and measured norm/scale cleanup. Generic
nonzero pivots only for actual emitted stage; not a complete decoder.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_transcript import Field
from .omega_tower_field import tensor as ftensor,term_xor,frame,linear_ops,linear_xor,tower,mul
from .omega_actual_tower import invcols,interp,polynomial_tensor,horner,powf,apply
from .r41_inplace_field import BASE3,_linear
from .r44_rolling_tensor import rolling_gates,base_order

F=Field(12);MASK=4095;DELTA=2048
def kmul(x,y):
    a,b=x&MASK,x>>12;c,d=y&MASK,y>>12
    ab=F.mul(a,c);bd=F.mul(b,d)
    return (ab^F.mul(DELTA,bd))|((F.mul(a^b,c^d)^ab)<<12)
def kconj(x):return x^(x>>12)
def knorm(x):
    y=kmul(x,kconj(x));assert y<4096;return y
def kinv(x):
    if not x:return 0
    return kmul(kconj(x),F.inv(knorm(x)))
def kpow(x,n):
    y=1
    while n:
        if n&1:y=kmul(y,x)
        x=kmul(x,x);n>>=1
    return y
def kappa(node):
    x=2*node;return DELTA^F.mul(x,x)^x
def alpha(node):return (1<<12)|(2*node)

@lru_cache(None)
def ktensor():
    # 6-coefficient tower over GF16: 11 evaluation points x rank9.
    order=(1<<24)-1;sp=19
    root=None
    for v in range(2,8192):
        a=kpow(v,order//15)
        if a==0 or len({kpow(a,i) for i in range(15)})!=15:continue
        for i in range(15):
            b=kpow(a,i)
            if kpow(b,4)^b^1==0:root=b;break
        if root is not None:break
    assert root is not None
    emb=[kpow(root,i) for i in range(4)]
    for w in range(4096,8192):
        B=[kmul(emb[j],kpow(w,i)) for i in range(6) for j in range(4)]
        try:R=invcols(B);break
        except ValueError:continue
    else:raise ArithmeticError('extension basis')
    pts=list(range(11));I=interp([[powf(x,j,sp) for j in range(11)] for x in pts],sp);res=[]
    for j,x in enumerate(pts):
        L=0
        for z in reversed([apply(emb,I[i][j]) for i in range(11)]):L=kmul(L,w)^z
        Ev=[horner([(c>>(4*i))&15 for i in range(6)],x,sp) for c in R]
        for a,b,o in polynomial_tensor(sp,2):
            l=sum(((a&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            r=sum(((b&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            res.append((l,r,kmul(L,apply(emb,o))))
    assert len(res)==99
    for i in range(24):
        for j in range(24):
            z=0
            for a,b,c in res:
                if a>>i&1 and b>>j&1:z^=c
            assert z==kmul(1<<i,1<<j)
    return tuple(res)

def pmul(a,b):
    if not a or not b:return []
    y=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,z in enumerate(b):y[i+j]^=F.mul(x,z)
    return y
def padd(a,b):return [(a[i] if i<len(a) else 0)^(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))]
def peval(p,x):
    y=0
    for a in reversed(p):y=F.mul(y,x)^a
    return y
def pevalK(p,x):
    y=0
    for a in reversed(p):y=kmul(y,x)^a
    return y
def trim(a):
    a=list(a)
    while a and not a[-1]:a.pop()
    return a
def pdiv(a,b):
    a=trim(a);b=trim(b)
    if not b:raise ValueError('zero polynomial')
    q=[0]*max(0,len(a)-len(b)+1);ci=F.inv(b[-1])
    while len(a)>=len(b):
        k=len(a)-len(b);v=F.mul(a[-1],ci);q[k]=v
        for i,x in enumerate(b):a[i+k]^=F.mul(v,x)
        a=trim(a)
    return trim(q),a
def pmod(a,b):return pdiv(a,b)[1]
def pinv(a,b):
    A=trim(b);B=trim(a);u=[];v=[1]
    while B:
        q,R=pdiv(A,B);A,B=B,R;u,v=v,padd(u,pmul(q,v))
    if len(A)!=1:raise ValueError('nonsimple locator')
    return pmod([F.mul(z,F.inv(A[0])) for z in u],b)

@lru_cache(None)
def node_chart(m):
    U=[1]
    for i in range(m):U=pmul(U,[kappa(i),1,1])
    cols=[]
    for r in range(1,2*m+1):
        p=U[r:]
        cols.append(tuple(pevalK(p,alpha(i)) for i in range(m)))
    return tuple(U),tuple(cols)

def chart(S):
    U,C=node_chart(len(S)//2);Y=[0]*(len(S)//2)
    for v,cs in zip(S,C):
        for i,c in enumerate(cs):Y[i]^=kmul(c,v)
    return Y

def chart_columns(m):
    _,C=node_chart(m)
    return tuple(sum(kmul(v,1<<b)<<(24*i) for i,v in enumerate(c)) for c in C for b in range(12))

def head_at(head,old,new):return head^F.mul((old^new)<<1,head>>12)

def extract(values,allow_tail=False):
    a=list(values);carry=1;flags=[]
    for i,y in enumerate(a):
        n=kmul(carry,y);d=carry
        for j in range(i):
            n,d=kmul(d^kmul(head_at(a[j],j,i),n),F.inv(kappa(i)^kappa(j))),n
        flip=n==0
        if flip:
            if not allow_tail:raise ValueError('zero pivot')
            n,d=d,n
        if not n:raise ValueError('zero projective vector')
        a[i]=kmul(d,kinv(n));carry=n;flags.append(flip)
    return a,carry,flags

def synthesize(heads,flags):
    m=len(heads);last=heads[-1]
    if flags[-1]:
        N=[0];D=[0,1]
    else:N=[1];D=[(last&MASK)^F.mul(2*(m-1),last>>12),last>>12]
    for i in range(m-2,-1,-1):
        h=heads[i];P=[(h&MASK)^F.mul(2*i,h>>12),h>>12]
        N,D=D,padd(pmul([kappa(i),1,1],N),pmul(P,D))
    return trim(N),trim(D)

def direct_error_values(S,allow_tail=True):
    m=len(S)//2;Y=chart(S);heads,c,flags=extract(Y,allow_tail);N,D=synthesize(heads,flags);U,_=node_chart(m)
    # This independent word-level route uses polynomial inversion/remainder
    # to recover the normalized Forney evaluator. Not gate-lowered here.
    der=[D[j] if j&1 else 0 for j in range(1,len(D))]
    R=pmod(pmul(N,pinv(der,D)),D)
    out={}
    for x in F.anti[:F.order]:
        if peval(D,x)==0:
            den=F.mul(x,peval(U,x));assert den
            v=F.mul(peval(R,x),F.inv(den))
            if v:out[x]=v
    return out,heads,c,flags,N,D

# Explicit measured primitive gates. PZ/PCZ classical parity controls are
# tuples of measurement indices. No measurement of a logical syndrome bit
# in the Z basis: HMR is X measurement with immediate/exact deferred debt.
class Emitter:
    def __init__(self):self.cbit=0
    def hmr(self,word):
        out=tuple(range(self.cbit,self.cbit+len(word)));self.cbit+=len(word)
        return out,tuple(('HMR',(q,), (b,)) for q,b in zip(word,out))

@lru_cache(None)
def product_template(d):
    t=ktensor() if d==24 else ftensor(d)
    if d==24:
        # Keep construction fast; use exact independent rank-term frames.
        return tuple(_linear(g for a,b,c in t for g in term_xor(a,b,c,range(d),range(d,2*d),range(2*d,3*d))))
    return tuple(rolling_gates(t,tuple(range(d)),tuple(range(d,2*d)),tuple(range(2*d,3*d)),base_order(d)))

def prod(d,a,b,c,delta=1):
    if delta==1:
        wires=tuple(a)+tuple(b)+tuple(c)
        for o,q in product_template(d):yield o,tuple(wires[i] for i in q),()
    else:
        for u,v,w in ftensor(d):
            for o,q in _linear(term_xor(u,v,mul(delta,w,d),a,b,c)):yield o,q,()

def lin(cols,word):
    for o,q in _linear(linear_ops(cols,word)):yield o,q,()
def lx(cols,a,b):
    for o,q in _linear(linear_xor(cols,a,b)):yield o,q,()
def xor(a,b):
    for i,j in zip(a,b):yield 'CX',(i,j),()
def swap(a,b):
    for i,j in zip(a,b):yield 'SWAP',(i,j),()
def constant(d,c,word):
    yield from lin([mul(1<<j,c,d) for j in range(d)],word)
def phase_prod(d,a,b,mask):
    T=ktensor() if d==24 else ftensor(d)
    for u,v,c in T:
        x,X=frame(u,a);y,Y=frame(v,b);p=tuple(mask[j] for j in range(d) if c>>j&1)
        for o,q in _linear(X+Y):yield o,q,()
        yield 'PCZ',(x,y),p
        for o,q in _linear(Y[::-1]+X[::-1]):yield o,q,()
def norm(d,u,v,t,delta):
    k=d//2
    yield from prod(k,u,v,t)
    sq=[mul(1<<j,1<<j,k) for j in range(k)]
    yield from lx(sq,u,t);yield from lx([mul(delta,x,k) for x in sq],v,t)

def deferred(builder,d,a,b,tmp):
    yield from prod(d,a,b,tmp);yield from swap(a,tmp)
    mask,g=builder.hmr(tmp);yield from g
    return mask

def inverse_measured(builder,d,x,scratch):
    if d==3:
        for o,q in BASE3:yield o,tuple(x[i] for i in q),()
        return
    k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
    yield from lin([reverse[1<<i] for i in range(d)],x)
    u,v=x[:k],x[k:];N=tuple(scratch[:k]);rest=tuple(scratch[k:k+k])
    yield from norm(d,u,v,N,delta);yield from inverse_measured(builder,k,N,rest)
    m1=yield from deferred(builder,k,u,N,rest);m2=yield from deferred(builder,k,v,N,rest)
    yield from inverse_measured(builder,k,N,rest)
    yield from phase_prod(k,u,N,m1);yield from phase_prod(k,v,N,m2)
    yield from inverse_measured(builder,k,N,rest)
    yield from xor(v,u);yield from norm(d,u,v,N,delta)
    yield from lin(B,x)

def scaleK(builder,a,b,scratch,divide=False):
    N=tuple(scratch[:12]);tmp=tuple(scratch[12:24]);u,v=b[:12],b[12:]
    if divide:
        yield from xor(v,u);m=yield from deferred(builder,24,a,b,scratch);yield from xor(v,u)
        yield from norm(24,u,v,N,DELTA);yield from inverse_measured(builder,12,N,tmp)
        m1=yield from deferred(builder,12,a[:12],N,tmp);m2=yield from deferred(builder,12,a[12:],N,tmp)
        yield from inverse_measured(builder,12,N,tmp)
        yield from phase_prod(12,a[:12],N,m1);yield from phase_prod(12,a[12:],N,m2)
        yield from norm(24,u,v,N,DELTA)
        yield from phase_prod(24,a,b,m)
    else:
        m=yield from deferred(builder,24,a,b,scratch)
        yield from norm(24,u,v,N,DELTA);yield from inverse_measured(builder,12,N,tmp)
        # low of a*conj(b), then high, with only one F12 product buffer.
        yield from xor(v,u);yield from prod(12,a[:12],u,tmp);yield from xor(v,u)
        yield from prod(12,a[12:],v,tmp,DELTA);yield from phase_prod(12,tmp,N,m[:12])
        yield from prod(12,a[12:],v,tmp,DELTA);yield from xor(v,u);yield from prod(12,a[:12],u,tmp);yield from xor(v,u)
        yield from prod(12,a[:12],v,tmp);yield from prod(12,a[12:],u,tmp);yield from phase_prod(12,tmp,N,m[12:])
        yield from prod(12,a[12:],u,tmp);yield from prod(12,a[:12],v,tmp)
        yield from inverse_measured(builder,12,N,tmp);yield from norm(24,u,v,N,DELTA)

@lru_cache(None)
def chart_gates(m):
    return tuple(lin(chart_columns(m),tuple(range(24*m))))

def extract_gates(m,builder,reverse=False,with_chart=True,fast=False,projector=None):
    base=24*m;carry=tuple(range(base,base+24));scratch=tuple(range(base+24,base+48+int(fast)));scale=scaleK_fast if fast else scaleK
    if projector is not None:
        if not fast:raise ValueError("custom projector requires fast R45 route")
        from functools import partial
        scale=partial(scaleK_fast,projector=projector)
    if not reverse:
        if with_chart:yield from chart_gates(m)
        yield 'X',(carry[0],),()
        for i in range(m):
            slot=tuple(range(24*i,24*(i+1)));n=slot;d=carry
            if i:yield from scale(builder,n,d,scratch,False)
            for j in range(i):
                head=tuple(range(24*j,24*(j+1)));c=2*(i^j);cols=[F.mul(c,1<<b) for b in range(12)]
                yield from lx(cols,head[12:],head[:12]);yield from prod(24,head,n,d);yield from lx(cols,head[12:],head[:12])
                k=F.inv(kappa(i)^kappa(j));yield from constant(12,k,d[:12]);yield from constant(12,k,d[12:]);n,d=d,n
            yield from scale(builder,d,n,scratch,True)
            if i%2==0:yield from swap(n,d)
    else:
        for i in range(m-1,-1,-1):
            slot=tuple(range(24*i,24*(i+1)));n=carry;d=slot
            if i%2==0:yield from swap(n,d);n,d=d,n
            yield from scale(builder,d,n,scratch,False)
            for j in range(i-1,-1,-1):
                n,d=d,n;k=kappa(i)^kappa(j);yield from constant(12,k,d[:12]);yield from constant(12,k,d[12:])
                head=tuple(range(24*j,24*(j+1)));cols=[F.mul(2*(i^j),1<<b) for b in range(12)]
                yield from lx(cols,head[12:],head[:12]);yield from prod(24,head,n,d);yield from lx(cols,head[12:],head[:12])
            if i:yield from scale(builder,n,d,scratch,True)
        yield 'X',(carry[0],),()
        if with_chart:yield from chart_gates(m)[::-1]

def simulate_lanes(inputs,width,gates,seed=4511,initial_classical=None):
    from random import Random
    rng=Random(seed);cnt=Counter();bits=[0]*width;phase=0;cb=dict(initial_classical or {});allones=(1<<len(inputs))-1
    for lane,x in enumerate(inputs):
        for i in range(width):
            if x>>i&1:bits[i]|=1<<lane
    for o,q,c in gates:
        cnt[o]+=1
        if o=='X':bits[q[0]]^=allones
        elif o=='CX':x,y=q;bits[y]^=bits[x]
        elif o=='CCX':x,y,z=q;bits[z]^=bits[x]&bits[y]
        elif o=='SWAP':x,y=q;bits[x],bits[y]=bits[y],bits[x]
        elif o=='HMR':
            x,=q;b,=c;mask=rng.getrandbits(len(inputs));phase^=mask&bits[x];bits[x]=0;cb[b]=mask
        elif o in ('PCZ','PCX','PZ'):
            mask=0
            for b in c:mask^=cb[b]
            if o=='PCZ':x,y=q;phase^=mask&bits[x]&bits[y]
            elif o=='PCX':x,y=q;bits[y]^=mask&bits[x]
            else: x,=q;phase^=mask&bits[x]
        elif o=='PCZB':
            x,y=q;mask=0
            for a,b in c:mask^=cb[a]&cb[b]
            phase^=mask&bits[x]&bits[y]
        elif o in ('BIT_STORE0','BIT_STORE1','BIT_INVERT'):
            if q or len(c) not in (1,2):raise ValueError('classical bit operation')
            target=c[0];mask=allones if len(c)==1 else cb[c[1]]
            if o=='BIT_INVERT':cb[target]=cb.get(target,0)^mask
            elif o=='BIT_STORE0':cb[target]=cb.get(target,0)&~mask
            else:cb[target]=cb.get(target,0)|mask
        elif o=='CZ':x,y=q;phase^=bits[x]&bits[y]
        else:raise ValueError(o)
    out=[sum(((v>>i)&1)<<j for j,v in enumerate(bits)) for i in range(len(inputs))]
    return out,phase,dict(cnt)

def _phase_prod_forms(d,a,b,forms):
    T=ktensor() if d==24 else ftensor(d)
    for u,v,c in T:
        x,X=frame(u,a);y,Y=frame(v,b);p=tuple(k for j in range(d) if c>>j&1 for k in forms[j])
        for o,q in _linear(X+Y):yield o,q,()
        yield 'PCZ',(x,y),p
        for o,q in _linear(Y[::-1]+X[::-1]):yield o,q,()

def _linear_phase(cols,word,mask):
    for i,c in enumerate(cols):
        yield 'PZ',(word[i],),tuple(mask[j] for j in range(len(mask)) if c>>j&1)

def norm_phase(d,u,v,delta,mask):
    k=d//2;sq=[mul(1<<j,1<<j,k) for j in range(k)]
    yield from phase_prod(k,u,v,mask)
    yield from _linear_phase(sq,u,mask);yield from _linear_phase([mul(delta,x,k) for x in sq],v,mask)

def phase_inverse(builder,d,x,mask,scratch):
    if d==3:
        from .omega_tower_field import quadratic3
        for form,c in quadratic3():
            q=tuple(x[j] for j in range(3) if form>>j&1);m=tuple(mask[j] for j in range(3) if c>>j&1)
            yield ('PZ' if len(q)==1 else 'PCZ'),q,m
        return
    k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
    yield from lin([reverse[1<<i] for i in range(d)],x)
    u,v=x[:k],x[k:];N=tuple(scratch[:k]);rest=tuple(scratch[k:2*k])
    forms=[tuple(mask[j] for j in range(d) if c>>j&1) for c in B]
    yield from norm(d,u,v,N,delta);yield from inverse_measured(builder,k,N,rest)
    yield from xor(v,u);yield from _phase_prod_forms(k,u,N,forms[:k]);yield from xor(v,u)
    yield from _phase_prod_forms(k,v,N,forms[k:])
    debt,g=builder.hmr(N);yield from g
    yield from norm(d,u,v,N,delta);yield from phase_inverse(builder,k,N,debt,rest)
    m,g=builder.hmr(N);yield from g;yield from norm_phase(d,u,v,delta,m)
    yield from lin(B,x)

@lru_cache(None)
def projected_forms(c):
    from .r42_syndrome_character import dual_tables
    _,rv=dual_tables(12);a,b=c&MASK,c>>12
    columns=[F.mul(rv[1<<i],a) for i in range(12)]+[F.mul(rv[1<<i],b) for i in range(12)]
    return tuple(tuple(i for i,v in enumerate(columns) if v>>j&1) for j in range(12))

def projected_product(builder,a,b,target,mask,helper):
    # Compute one trace-dual projection of the product. Classical masks
    # select the linear output fanout, not the nonlinear rank structure.
    for u,v,c in ktensor():
        x,X=frame(u,a);y,Y=frame(v,b)
        for o,q in _linear(X+Y):yield o,q,()
        yield 'CCX',(x,y,helper),()
        for j,inds in enumerate(projected_forms(c)):
            if inds:yield 'PCX',(helper,target[j]),tuple(mask[i] for i in inds)
        m,g=builder.hmr((helper,));yield from g;yield 'PCZ',(x,y),m
        for o,q in _linear(Y[::-1]+X[::-1]):yield o,q,()

def projected_phase(a,b,mask,other):
    for u,v,c in ktensor():
        x,X=frame(u,a);y,Y=frame(v,b)
        for o,q in _linear(X+Y):yield o,q,()
        pairs=tuple((mask[i],other[j]) for j,inds in enumerate(projected_forms(c)) for i in inds)
        yield 'PCZB',(x,y),pairs
        for o,q in _linear(Y[::-1]+X[::-1]):yield o,q,()

def trace_product12(a,b):
    from .r42_syndrome_character import trace
    for u,v,c in ftensor(12):
        if not trace(c,F):continue
        x,X=frame(u,a);y,Y=frame(v,b)
        for o,q in _linear(X+Y):yield o,q,()
        yield 'CZ',(x,y),()
        for o,q in _linear(Y[::-1]+X[::-1]):yield o,q,()

def scaleK_fast(builder,a,b,scratch,divide=False,projector=None):
    N=tuple(scratch[:12]);tmp=tuple(scratch[12:24]);helper=scratch[24];u,v=b[:12],b[12:]
    if divide:
        yield from xor(v,u);m=yield from deferred(builder,24,a,b,scratch[:24]);yield from xor(v,u)
        yield from norm(24,u,v,N,DELTA);yield from inverse_measured(builder,12,N,tmp)
        m1=yield from deferred(builder,12,a[:12],N,tmp);m2=yield from deferred(builder,12,a[12:],N,tmp)
        debt,g=builder.hmr(N);yield from g
        yield from norm(24,u,v,N,DELTA);yield from phase_inverse(builder,12,N,debt,tmp)
        yield from phase_prod(12,a[:12],N,m1);yield from phase_prod(12,a[12:],N,m2)
        mn,g=builder.hmr(N);yield from g;yield from norm_phase(24,u,v,DELTA,mn)
        yield from phase_prod(24,a,b,m)
    else:
        m=yield from deferred(builder,24,a,b,scratch[:24])
        yield from norm(24,u,v,N,DELTA);yield from inverse_measured(builder,12,N,tmp)
        yield from xor(v,u)
        yield from (projector or projected_product)(builder,a,b,tmp,m,helper)
        yield from trace_product12(tmp,N)
        mW,g=builder.hmr(tmp);yield from g;yield from projected_phase(a,b,m,mW)
        yield from xor(v,u)
        debt,g=builder.hmr(N);yield from g
        yield from norm(24,u,v,N,DELTA);yield from phase_inverse(builder,12,N,debt,tmp)
        mn,g=builder.hmr(N);yield from g;yield from norm_phase(24,u,v,DELTA,mn)
