"""Exact subfield-tower arithmetic discovery and inverse-synthesis recipe.
The optimizer is independent of Kickmix; emit a small monomial circuit IR.
GF(2^12) uses a GF(2^6) quadratic tower, GF(2^6) uses GF(2^3).
GF(2^6) multiplication separately uses a GF(4) cubic interpolation tensor.
All denominator-zero cases use inv(0)=0. No promise of full DQI replacement.
"""
from functools import lru_cache

MOD={2:7,3:11,6:67,12:4179}
def mul(a,b,d):
    p=MOD[d];z=0
    while b:
        if b&1:z^=a
        a<<=1;b>>=1
        if a>>d:a^=p
    return z
def power(a,k,d):
    z=1
    while k:
        if k&1:z=mul(z,a,d)
        a=mul(a,a,d);k>>=1
    return z
def inv(a,d):return power(a,(1<<d)-2,d)
def horner(coeff,x,d):
    z=0
    for a in reversed(coeff):z=mul(z,x,d)^a
    return z

def linmap(columns,x):
    z=0
    for i,c in enumerate(columns):
        if x>>i&1:z^=c
    return z

@lru_cache(maxsize=None)
def embedding(d,k):
    p=MOD[k];poly=[p>>j&1 for j in range(k+1)]
    b=next(x for x in range(2,1<<d) if horner(poly,x,d)==0)
    return tuple(power(b,i,d) for i in range(k))
def embed(d,k,x):return linmap(embedding(d,k),x)

@lru_cache(maxsize=None)
def tower(d,k,trace_one=False):
    if d%k:raise ValueError('tower degree')
    ext=d//k
    for w in range(2,1<<d):
        if trace_one and (power(w,1<<k,d)^w)!=1:continue
        B=tuple(mul(embed(d,k,1<<j),power(w,i,d),d) for i in range(ext) for j in range(k))
        rev={linmap(B,x):x for x in range(1<<d)}
        if len(rev)==1<<d:return w,B,tuple(rev[x] for x in range(1<<d))
    raise ValueError('no tower')

def parity(x):return x.bit_count()&1

@lru_cache(maxsize=None)
def tensor(d):
    if d==2:return ((1,1,3),(2,2,1),(3,3,2))
    if d==3:
        # Polynomial CRT at 0,1,infinity and degree-two irreducible.
        def crt(c):
            x=[c>>i&1 for i in range(5)]
            return x[0]|(x[4]<<1)|((sum(x)&1)<<2)|((x[0]^x[2]^x[3])<<3)|((x[1]^x[2]^x[4])<<4)
        rev={crt(c):c for c in range(32)}
        out=[]
        for a,b in zip((1,4,7,5,6,3),(1,2,4,24,8,16)):
            x=rev[b]
            while x.bit_length()>3:x^=MOD[3]<<(x.bit_length()-4)
            out.append((a,a,x))
        return tuple(out)
    if d==6:
        # Five projective points over GF(4) interpolate a product of two
        # degree-two polynomials; each local GF(4) product has rank three.
        k=2;w,B,reverse=tower(d,k);pts=(0,1,2,3,None)
    elif d==12:
        k=3;w,B,reverse=tower(d,k);pts=tuple(range(7))
    else:raise ValueError('tensor degree')
    ext=d//k;t=2*ext-1
    # Invert interpolation rows over subfield via elimination.
    rows=[[power(x,j,k) if x is not None else int(j==t-1) for j in range(t)] for x in pts]
    A=[r+[int(i==j) for j in range(t)] for i,r in enumerate(rows)]
    for i in range(t):
        j=next(j for j in range(i,t) if A[j][i]);A[i],A[j]=A[j],A[i]
        a=inv(A[i][i],k);A[i]=[mul(a,x,k) for x in A[i]]
        for j in range(t):
            if j!=i:
                a=A[j][i];A[j]=[x^mul(a,y,k) for x,y in zip(A[j],A[i])]
    out=[]
    for i,x in enumerate(pts):
        L=horner([embed(d,k,A[j][t+i]) for j in range(t)],w,d)
        values=[]
        for bit in range(d):
            c=reverse[1<<bit];poly=[(c>>(k*j))&((1<<k)-1) for j in range(ext)]
            values.append(poly[-1] if x is None else horner(poly,x,k))
        for a,b,o in tensor(k):
            l=sum(parity(v&a)<<j for j,v in enumerate(values));r=sum(parity(v&b)<<j for j,v in enumerate(values))
            out.append((l,r,mul(L,embed(d,k,o),d)))
    return tuple(out)

def _ids(mask,qs):return [q for i,q in enumerate(qs) if mask>>i&1]

def linear_ops(columns,qs):
    """Implement invertible linear map in place (columns input-output)."""
    d=len(qs);rows=[sum(((c>>j)&1)<<i for i,c in enumerate(columns)) for j in range(d)]
    ops=[]
    for i in range(d):
        j=next(j for j in range(i,d) if rows[j]>>i&1)
        if i!=j:rows[i],rows[j]=rows[j],rows[i];ops.append(('SWAP',(qs[i],qs[j]),None,None))
        for j in range(d):
            if i!=j and rows[j]>>i&1:rows[j]^=rows[i];ops.append(('CX',(qs[i],qs[j]),None,None))
    if rows!=[1<<i for i in range(d)]:raise ValueError('linear inverse')
    return ops[::-1]

def linear_xor(columns,src,dst):
    return [('CX',(q,z),None,None) for i,q in enumerate(src) for z in _ids(columns[i],dst)]

def frame(mask,qs):
    v=_ids(mask,qs);return v[0],[('CX',(q,v[0]),None,None) for q in v[1:]]

def term_xor(a,b,c,left,right,target):
    x,X=frame(a,left);y,Y=frame(b,right);w=_ids(c,target);t=w[0]
    F=[('CX',(t,q),None,None) for q in w[1:]]
    return X+Y+F+[('CCX',(x,y,t),None,None)]+F[::-1]+Y[::-1]+X[::-1]

def quadratic3():
    coeff=[inv(i,3) for i in range(8)]
    for i in range(3):
        for j in range(8):
            if j>>i&1:coeff[j]^=coeff[j^(1<<i)]
    if coeff[0] or coeff[7]:raise ValueError('inverse not quadratic')
    return tuple((m,c) for m,c in enumerate(coeff) if c)

class Builder:
    def __init__(self,nq,base_path=None):self.nq=nq;self.bits=0;self.ops=[];self.base_path=base_path
    def add(self,ops):self.ops.extend(ops)
    def fresh(self,k):
        r=list(range(self.nq,self.nq+k));self.nq+=k;return r
    def hmr(self,qs):
        bits=list(range(self.bits,self.bits+len(qs)));self.bits+=len(qs)
        self.add([('HMR',(q,),b,None) for q,b in zip(qs,bits)]);return bits
    def mask_bit(self,c,bits):
        z=self.bits;self.bits+=1
        self.add([('BIT_STORE0',(),z,None)]+[('BIT_INVERT',(),z,b) for b in _ids(c,bits)])
        return z
    def phase_term(self,a,b,c,left,right,bits):
        x,X=frame(a,left);y,Y=frame(b,right);z=self.mask_bit(c,bits)
        self.add(X+Y+[('CZ',(x,y),None,z)]+Y[::-1]+X[::-1]+[('BIT_STORE0',(),z,None)])
    def product(self,d,left,right,out,remove=False):
        if remove:
            bits=self.hmr(out)
            for a,b,c in tensor(d):self.phase_term(a,b,c,left,right,bits)
        else:
            for a,b,c in tensor(d):self.add(term_xor(a,b,c,left,right,out))
    def linear_phase(self,cols,src,bits):
        for q,c in zip(src,cols):
            for b in _ids(c,bits):self.add([('Z',(q,),None,b)])
    def q3(self,src,dst,remove=False):
        if remove:
            bits=self.hmr(dst)
            for m,c in quadratic3():
                ids=_ids(m,src)
                for b in _ids(c,bits):self.add([(('Z' if len(ids)==1 else 'CZ'),tuple(ids),None,b)])
        else:
            for m,c in quadratic3():
                ids=_ids(m,src)
                if len(ids)==1:
                    self.add([('CX',(ids[0],q),None,None) for q in _ids(c,dst)])
                else:
                    w=_ids(c,dst);F=[('CX',(w[0],q),None,None) for q in w[1:]]
                    self.add(F+[('CCX',(*ids,w[0]),None,None)]+F[::-1])
    def construct(self,d,x,y):
        if d==3:self.q3(x,y);return {'d':d}
        k=d//2;w,B,reverse=tower(d,k,True)
        delta=reverse[mul(w,w^1,d)]
        if delta>>k:raise ValueError('norm constant')
        to=[reverse[1<<i] for i in range(d)]
        u,v=x[:k],x[k:];a,b=y[:k],y[k:]
        self.add(linear_ops(to,x))
        N=self.fresh(k);J=N if k==3 and self.base_path else self.fresh(k)
        uc=[mul(1<<i,1<<i,k) for i in range(k)]
        vc=[mul(delta,z,k) for z in uc]
        self.product(k,u,v,N);self.add(linear_xor(uc,u,N)+linear_xor(vc,v,N))
        if J==N:
            self.add([(o,tuple(N[i] for i in q),None,None) for o,*q in self.base_path])
            child={'inplace':True}
        else:child=self.construct(k,N,J)
        shear=[('CX',(q,p),None,None) for q,p in zip(v,u)]
        self.add(shear);self.product(k,u,J,a);self.product(k,v,J,b);self.add(shear)
        self.add(linear_ops(B,x));self.add(linear_ops(B,y))
        return {'d':d,'N':N,'J':J,'child':child}
    def destroy(self,d,x,y,scaf):
        if d==3:self.q3(x,y,True);return
        k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
        to=[reverse[1<<i] for i in range(d)]
        u,v=x[:k],x[k:];a,b=y[:k],y[k:];N=scaf['N'];J=scaf['J']
        self.add(linear_ops(to,x));self.add(linear_ops(to,y))
        shear=[('CX',(q,p),None,None) for q,p in zip(v,u)]
        self.add(shear);self.product(k,u,J,a,True);self.product(k,v,J,b,True);self.add(shear)
        if J==N:
            self.add([(o,tuple(N[i] for i in q),None,None) for o,*q in reversed(self.base_path)])
        else:self.destroy(k,N,J,scaf['child'])
        uc=[mul(1<<i,1<<i,k) for i in range(k)];vc=[mul(delta,z,k) for z in uc]
        bits=self.hmr(N);self.linear_phase(uc,u,bits);self.linear_phase(vc,v,bits)
        for A,B0,C in tensor(k):self.phase_term(A,B0,C,u,v,bits)
        self.add(linear_ops(B,x))

def inverse_recipe(d,base_path=None):
    if d not in (3,6,12):raise ValueError('supported degree')
    x=list(range(d));y=list(range(d,2*d));b=Builder(2*d,base_path);s=b.construct(d,x,y);cut=len(b.ops);b.destroy(d,x,y,s)
    return {'degree':d,'width':b.nq,'classical_bits':b.bits,'compute':b.ops[:cut],'uncompute':b.ops[cut:],'costed':sum(g[0]=='CCX' for g in b.ops),'scaffold':s}

def division_recipe(d,base_path=None):
    if d not in (3,6,12):raise ValueError('supported degree')
    a=list(range(d));x=list(range(d,2*d));y=list(range(2*d,3*d));b=Builder(3*d,base_path)
    invword=b.fresh(d);s=b.construct(d,x,invword);b.product(d,a,invword,y);cut=len(b.ops)
    b.product(d,a,invword,y,True);b.destroy(d,x,invword,s)
    return {'degree':d,'width':b.nq,'classical_bits':b.bits,'compute':b.ops[:cut],'uncompute':b.ops[cut:],'costed':sum(g[0]=='CCX' for g in b.ops),'scaffold':s,'kind':'division'}


def compact_classical(recipe):
    """Interval-color the classical measurement/parity lifetimes. No quantum
    storage is added and the random *generation*, not physical bit ID, is
    the logical outcome. Independent checker treats each HMR as fresh."""
    from heapq import heappop,heappush
    ops=recipe['compute']+recipe['uncompute'];ranges={}
    for i,(_,__,b,h) in enumerate(ops):
        for q in (b,h):
            if q is not None:
                if q not in ranges:ranges[q]=[i,i]
                else:ranges[q][1]=i
    live=[];free=[];loc={};peak=0
    for q,(a,z) in sorted(ranges.items(),key=lambda z:z[1][0]):
        while live and live[0][0]<a:
            _,j=heappop(live);heappush(free,j)
        if free:j=heappop(free)
        else:j=peak;peak+=1
        loc[q]=j;heappush(live,(z,j))
    new=[(o,q,loc[b] if b is not None else None,loc[h] if h is not None else None) for o,q,b,h in ops]
    k=len(recipe['compute'])
    return {**recipe,'compute':new[:k],'uncompute':new[k:],'classical_bits':peak,'uncompacted_classical_bits':recipe['classical_bits']}
