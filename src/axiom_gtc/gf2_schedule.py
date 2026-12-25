"""Reversible parity-frame scheduling for exact bilinear tensor terms.

Three disjoint n-bit registers. A term (a,b,v) adds v*(a.x)*(b.y) to
the arbitrary target. The frames stay invertible and are closed at exit.
"""
from .gf2_quadratic import bits

def parity(x):return x.bit_count()&1

class Frame:
    def __init__(self,n,offset,ops):
        self.n=n;self.off=offset;self.ops=ops
        self.rows=[1<<i for i in range(n)]
        self.cols=self.rows.copy()
    def cx(self,i,j):
        self.rows[j]^=self.rows[i];self.cols[i]^=self.cols[j]
        self.ops.append(('CX',self.off+i,self.off+j))
    def row_coords(self,a):return sum(parity(a&c)<<i for i,c in enumerate(self.cols))
    def dir_coords(self,v):return sum(parity(v&r)<<i for i,r in enumerate(self.rows))
    def set_row(self,a,next_a=0):
        m=self.row_coords(a);assert m
        # Choose a pivot that minimizes the next parity cost, then wire index.
        nm=self.row_coords(next_a)
        i=min(bits(m),key=lambda p:((nm ^ ((m^(1<<p)) if nm>>p&1 else 0)).bit_count(),p))
        for j in bits(m^(1<<i)):self.cx(j,i)
        assert self.rows[i]==a
        return self.off+i
    def set_dir(self,v,next_v=0):
        m=self.dir_coords(v);assert m
        nm=self.dir_coords(next_v)
        i=min(bits(m),key=lambda p:((nm ^ ((m^(1<<p)) if nm>>p&1 else 0)).bit_count(),p))
        for j in bits(m^(1<<i)):self.cx(i,j)
        assert self.dir_coords(v)==1<<i
        return self.off+i
    def close(self):
        for i in range(self.n):
            if not self.rows[i]>>i&1:
                j=next(j for j in range(i+1,self.n) if self.rows[j]>>i&1)
                # Three CNOTs, no ancilla, row swap.
                self.cx(j,i);self.cx(i,j);self.cx(j,i)
            for j in range(self.n):
                if i!=j and self.rows[j]>>i&1:self.cx(i,j)
        assert self.rows==self.cols==[1<<i for i in range(self.n)]

def schedule(terms,n,order=None,*,greedy=False,tie_seed=0):
    terms=tuple(tuple(t) for t in terms);n=int(n)
    if not 1<=n<=32 or not terms or any(len(t)!=3 or any(type(v) is not int or not 0<v<1<<n for v in t) for t in terms):
        raise ValueError("invalid bounded bilinear terms")
    rem=list(range(len(terms))) if order is None else list(order)
    if sorted(rem)!=list(range(len(terms))):raise ValueError("not a permutation")
    ops=[];a,b,v=Frame(n,0,ops),Frame(n,n,ops),Frame(n,2*n,ops);used=[]
    import random
    rng=random.Random(tie_seed)
    while rem:
        if greedy:
            scores=[a.row_coords(terms[k][0]).bit_count()+b.row_coords(terms[k][1]).bit_count()+v.dir_coords(terms[k][2]).bit_count() for k in rem]
            low=min(scores);i=rng.choice([j for j,s in enumerate(scores) if s==low])
        else:i=0
        k=rem.pop(i);l,r,o=terms[k];used.append(k)
        nxt=terms[rem[0]] if rem else (0,0,0)
        x=a.set_row(l,nxt[0]);y=b.set_row(r,nxt[1]);z=v.set_dir(o,nxt[2]);ops.append(('CCX',x,y,z))
    for f in (a,b,v):f.close()
    return tuple(ops),tuple(used)

def direct(terms,n):
    ops=[]
    for a,b,v in terms:
        x=bits(a)[0];y=n+bits(b)[0];z=2*n+bits(v)[0]
        prep=[('CX',i,x) for i in bits(a) if i!=x]+[('CX',n+i,y) for i in bits(b) if n+i!=y]+[('CX',z,2*n+i) for i in bits(v) if 2*n+i!=z]
        ops.extend(prep);ops.append(('CCX',x,y,z));ops.extend(reversed(prep))
    return tuple(ops)
