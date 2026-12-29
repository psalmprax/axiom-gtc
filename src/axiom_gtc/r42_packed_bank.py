"""Reversible Laurent quotient -> packed monic P,Q, no second coefficient bank.

Input block: (d-1 zeros, c, A[d-1],...,A[0]), c != 0,
followed by old P (k coeffs), monic old Q (k stored coeffs).
Output P_new=c Q, Q_new=(A/c) Q + P/c, deg Q_new=k+d.
In characteristic 2 all triangular additions are XOR. At the top d
coefficients process low to high so each normalized A source is intact.
The new numerator degree uniquely identifies the preceding denominator
degree k, so a word-level inverse can parse the packed bank (given total
degree). Fixed schedule gate lowering does not solve quantum branching.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_transcript import quotient_blocks, Field
from .r41_series_gates import inverse_compute,_map,product_template,_word
from .r41_generic_oracle import _constant,_constxor,_zero_toggle,simulate_signed
from .omega_tower_field import linear_ops,mul
from .r41_inplace_field import _linear

@lru_cache(None)
def block_plan(m,k,d):
    if k<0 or d<1 or m<0:raise ValueError('block shape')
    z=list(range(m,m+d-1));c=m+d-1
    b=list(range(m+2*d-1,m+d-1,-1))
    p=list(range(m+2*d,m+2*d+k));q=list(range(m+2*d+k,m+2*d+2*k))
    out=[('BEGIN',c)]
    for i in p+b:out.append(('DIV',i,c))
    # Targets correspond to coefficient positions, sources B are normalized.
    targets=p+b
    for j,t in enumerate(targets):
        for a,bword in enumerate(b):
            if 0<=j-a<k:out.append(('MUL_XOR',bword,q[j-a],t))
        if 0<=j-d<k:out.append(('XOR',q[j-d],t))
    for i in q:out.append(('SCALE',i,c))
    out.append(('END',c))
    desired=q+[c]+z+targets
    labels=list(range(m,m+2*(k+d)))
    for i,v in enumerate(desired):
        j=labels.index(v)
        if i!=j:
            out.append(('SWAP',m+i,m+j));labels[i],labels[j]=labels[j],labels[i]
    return tuple(out)

@lru_cache(None)
def plan(degrees):
    k=0;m=2*sum(degrees);g=[]
    for d in reversed(degrees):
        m-=2*d;g.extend(block_plan(m,k,d));k+=d
    return tuple(g)

def run_plan(a,f,ops,reverse=False):
    for op,*q in (reversed(ops) if reverse else ops):
        if op in ('BEGIN','END'):continue
        if reverse:op={'SCALE':'DIV','DIV':'SCALE'}.get(op,op)
        if op in ('SCALE','DIV'):
            i,c=q
            if not a[c]:raise ValueError('zero leading coefficient')
            a[i]=f.mul(a[i], f.inv(a[c]) if op=='DIV' else a[c])
        elif op=='MUL_XOR':i,j,t=q;a[t]^=f.mul(a[i],a[j])
        elif op=='XOR':i,t=q;a[t]^=a[i]
        elif op=='SWAP':i,j=q;a[i],a[j]=a[j],a[i]
        else:raise ValueError(op)
    return a

def encode(a,f):
    blocks=quotient_blocks(a)
    if any(not complete for _,_,_,complete in blocks):raise ValueError('incomplete Laurent block')
    degrees=tuple(d for _,d,_,_ in blocks);t=sum(degrees)
    if any(a[2*t:]):raise ValueError('nonzero unused payload')
    return run_plan(a,f,plan(degrees)),t

def decode(a,t,f):
    if not 0<=2*t<=len(a) or any(a[2*t:]):raise ValueError('invalid packed size/padding')
    m=0
    while t:
        p=a[m:m+t];k=next((i for i in range(t-1,-1,-1) if p[i]),-1)
        if k<0:raise ValueError('zero numerator at positive degree')
        d=t-k
        run_plan(a,f,block_plan(m,k,d),True)
        m+=2*d;t=k
    return a

def value_at(a,t,x,f):
    if not t:return 0
    p=0;q=f.power(x,t);D=q if t&1 else 0
    for i in range(t):
        v=f.power(x,i)
        p^=f.mul(v,a[i]);b=f.mul(v,a[t+i]);q^=b
        if i&1:D^=b
    if q:return 0
    if not D:raise ValueError('multiple root')
    return f.mul(p,f.inv(D))

def _xor(a,b):
    for i,j in zip(a,b):yield 'CX',(i,j)
def _swap(a,b):
    for i,j in zip(a,b):yield 'SWAP',(i,j)
def _mul(a,b,c,d):
    yield from _map(product_template(d),tuple(a)+tuple(b)+tuple(c))
def _addconst(a,v):
    for i,q in enumerate(a):
        if v>>i&1:yield 'X',(q,)

def packed_gates(n,d,degrees):
    if any(x<1 for x in degrees) or 2*sum(degrees)>n:raise ValueError('invalid degree plan')
    w,invops=inverse_compute(d);base=n*d
    ci=tuple(range(base,base+d));aux=tuple(range(base,base+w-d));temp=tuple(range(base+w-d,base+w))
    word=lambda i:_word(d,i)
    for op,*q in plan(tuple(degrees)):
        if op in ('BEGIN','END'):
            yield from _map(invops if op=='BEGIN' else invops[::-1],word(q[0])+aux)
        elif op in ('DIV','SCALE'):
            i,c=q;a=word(i);c=word(c);b,e=(ci,c) if op=='DIV' else (c,ci)
            yield from _mul(a,b,temp,d);yield from _swap(a,temp);yield from _mul(a,e,temp,d)
        elif op=='MUL_XOR':i,j,t=q;yield from _mul(word(i),word(j),word(t),d)
        elif op=='XOR':i,j=q;yield from _xor(word(i),word(j))
        elif op=='SWAP':i,j=q;yield from _swap(word(i),word(j))
        else:raise ValueError(op)

def packed_counts(n,d,degrees):
    c=Counter();w,invops=inverse_compute(d)
    ops=Counter(op for op,*_ in plan(tuple(degrees)))
    inv=Counter(o for o,*_ in invops);prod=Counter(o for o,*_ in product_template(d))
    c.update({o:v*(ops['BEGIN']+ops['END']) for o,v in inv.items()})
    c.update({o:v*(2*(ops['DIV']+ops['SCALE'])+ops['MUL_XOR']) for o,v in prod.items()})
    c['SWAP']+=d*(ops['DIV']+ops['SCALE']+ops['SWAP'])
    c['CX']+=d*ops['XOR']
    return dict(+c)

def _chart(n,d,t,x,incremental=False):
    f=Field(d);p=_word(d,0);q=_word(d,t)
    for i in range(1,t):
        coefficient=1 if incremental else f.power(x,i)
        yield from _constxor(d,_word(d,i),p,coefficient)
        yield from _constxor(d,_word(d,t+i),q,coefficient)
    yield from _addconst(q,f.power(x,t))
    if t<2:return
    # q[1] becomes D=x Q'(x) with q(x) already computed in q[0].
    D=_word(d,t+1)
    if not incremental:yield from _constant(d,D,x)
    for i in range(3,t,2):
        yield from _constxor(d,_word(d,t+i),D,1 if incremental else f.power(x,i))
    if t&1:yield from _addconst(D,f.power(x,t))

def _phase(n,d,t,x,mask):
    if not mask or not t:return
    base=n*d;w,invops=inverse_compute(d);aux=tuple(range(base,base+w-d))
    flag=base+w-d;h=flag+1
    p=_word(d,0);q=_word(d,t)
    z=tuple(_zero_toggle(q,flag,aux[:max(0,d-2)]))
    yield from z
    if t==1:
        f=Field(d);cols=[mul(1<<j,f.inv(x),d) for j in range(d)]
        for j,c in enumerate(cols):
            if (mask&c).bit_count()&1:yield 'CZ',(flag,p[j])
    else:
        D=_word(d,t+1);y=aux[:d];mapping=D+aux
        yield from _map(invops,mapping)
        # Nonzero trace functional of product is a nondegenerate bilinear
        # form. Transform P using its invertible dual-coordinate matrix.
        cols=[sum(((mask & mul(1<<i,1<<j,d)).bit_count()&1)<<j for j in range(d)) for i in range(d)]
        dual=tuple(_linear(linear_ops(cols,p)))
        yield from dual
        for a,b in zip(p,y):
            yield 'CCX',(a,b,h);yield 'CZ',(flag,h);yield 'CCX',(a,b,h)
        yield from dual[::-1]
        yield from _map(invops[::-1],mapping)
    yield from z[::-1]

@lru_cache(None)
def root_gates(n,d,t,x,mask,incremental=False):
    if not t or not mask:return ()
    chart=tuple(_chart(n,d,t,x,incremental))
    return chart+tuple(_phase(n,d,t,x,mask))+chart[::-1]

def _advance(n,d,t):
    f=Field(d)
    for i in range(1,t):
        v=f.power(f.primitive,i)
        yield from _constant(d,_word(d,i),v)
        yield from _constant(d,_word(d,t+i),v)

def scan_gates(n,d,t,masks,incremental=False):
    f=Field(d)
    if len(masks)!=f.order:raise ValueError('mask count')
    advance=tuple(_advance(n,d,t)) if incremental else ()
    for j,mask in enumerate(masks):
        x=f.power(f.primitive,j)
        yield from root_gates(n,d,t,x,mask,incremental)
        yield from advance # entire field cycle restores every coefficient

def full_oracle(n,d,degrees,masks,incremental=False):
    if n*d>128:raise ValueError('small actual emission only')
    from .r41_series_gates import scaled_reciprocal_gates
    # Only for a known fixed quotient schedule, starts include the gap.
    starts=[];m=0
    for k in degrees:starts.append(m+k-1);m+=2*k
    transcript=tuple(g for i in starts for g in scaled_reciprocal_gates(n,d,i))
    packed=tuple(packed_gates(n,d,tuple(degrees)))
    yield from transcript;yield from packed
    yield from scan_gates(n,d,sum(degrees),masks,incremental)
    yield from packed[::-1];yield from transcript[::-1]

def oracle_width(n,d):
    w,_=inverse_compute(d)
    return n*d+max(w,w-d+2)

def scan_counts(n,d,t,masks,incremental=False):
    """Exact gate counts from component schedules, no large circuit allocation."""
    f=Field(d)
    if len(masks)!=f.order:raise ValueError('mask count')
    if not t:return {}
    @lru_cache(None)
    def cx(v):return sum(mul(1<<j,v,d).bit_count() for j in range(d))
    @lru_cache(None)
    def linear(v):
        return Counter(o for o,q in _constant(d,_word(d,0),v))
    @lru_cache(None)
    def dual_count(mask):
        cols=[sum(((mask & mul(1<<i,1<<j,d)).bit_count()&1)<<j for j in range(d)) for i in range(d)]
        return Counter(o for o,q in _linear(linear_ops(cols,_word(d,0))))
    result=Counter()
    if incremental:
        for i in range(1,t):
            for op,count in linear(f.power(f.primitive,i)).items():result[op]+=2*f.order*count
    for j,mask in enumerate(masks):
        if not mask:continue
        x=f.power(f.primitive,j);xt=f.power(x,t);chart=Counter(X=xt.bit_count()*(1+(t>1 and bool(t&1))))
        for i in range(1,t):
            chart['CX']+=2*cx(1 if incremental else f.power(x,i))
        if t>=2:
            if not incremental:chart.update(linear(x))
            for i in range(3,t,2):chart['CX']+=cx(1 if incremental else f.power(x,i))
        result.update({k:2*v for k,v in chart.items()})
        base=n*d;w,invops=inverse_compute(d);aux=tuple(range(base,base+w-d));flag=base+w-d
        zero=Counter(o for o,q in _zero_toggle(_word(d,t),flag,aux[:max(0,d-2)]))
        result.update({k:2*v for k,v in zero.items()})
        if t==1:
            result['CZ']+=sum((mask&mul(1<<i,f.inv(x),d)).bit_count()&1 for i in range(d))
        else:
            result.update({k:2*v for k,v in Counter(o for o,*q in invops).items()})
            result.update({k:2*v for k,v in dual_count(mask).items()})
            result['CCX']+=2*d;result['CZ']+=d
    return dict(result)

def dynamic_small_oracle(d,masks,incremental=False):
    """Single coherent circuit for all valid length-four syndromes (GF(8/64)).
    No host degree selection. Reserved flags A/B/C and zero-test/control
    workspace are returned clean. This is intentionally a small proof only.
    """
    from .r41_series_gates import scaled_reciprocal_gates
    from .r41_generic_oracle import _controlled
    n=4;A=oracle_width(n,d);B=A+1;C=A+2;tmp=A+3;h=A+4
    zhelpers=tuple(range(n*d,n*d+max(0,d-2)))
    def zero(word,flag):return tuple(_zero_toggle(_word(d,word),flag,zhelpers))
    def controlled(gates,flag):
        for op,q in gates:
            if op=='CZ':
                a,b=q;yield 'CCX',(flag,a,h);yield 'CZ',(h,b);yield 'CCX',(flag,a,h)
            else:yield from _controlled((op,q),flag,h)
    def block(deg):
        p=tuple(packed_gates(n,d,deg));return p+tuple(scan_gates(n,d,sum(deg),masks,incremental))+p[::-1]
    # A = (s0!=0), B = (!A && s1!=0).
    za=zero(0,A);zb=zero(1,tmp)
    yield from za;yield 'X',(A,)
    yield from zb;yield 'X',(tmp,);yield 'X',(A,);yield 'CCX',(A,tmp,B);yield 'X',(A,);yield 'X',(tmp,);yield from zb[::-1]
    f0=tuple(scaled_reciprocal_gates(n,d,0));f1=tuple(scaled_reciprocal_gates(n,d,1));f2=tuple(scaled_reciprocal_gates(n,d,2))
    yield from controlled(f0,A);yield from controlled(f1,B)
    zc=zero(2,tmp);ccompute=zc+(('X',(tmp,)),('CCX',(A,tmp,C)),('X',(tmp,)))+zc[::-1]
    yield from ccompute;yield from controlled(f2,C)
    yield from controlled(block((2,)),B)
    yield from controlled(block((1,1)),C)
    # A xor C is exactly weight one on the valid input promise.
    yield 'CX',(C,A);yield from controlled(block((1,)),A);yield 'CX',(C,A)
    yield from controlled(f2[::-1],C);yield from ccompute[::-1]
    yield from controlled(f1[::-1],B);yield from controlled(f0[::-1],A)
    yield from zb;yield 'X',(tmp,);yield 'X',(A,);yield 'CCX',(A,tmp,B);yield 'X',(A,);yield 'X',(tmp,);yield from zb[::-1]
    yield 'X',(A,);yield from za[::-1]
