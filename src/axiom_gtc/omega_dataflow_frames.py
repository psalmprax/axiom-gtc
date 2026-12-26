"""Width-preserving resource sharing for reversible bilinear accumulators.

Generalizes the existing moving-F2-frame method to rectangular outputs.
Compiler searches are bounded; exact ANF/phase checking is external.
"""
from random import Random

def bits(x):
    while x:
        b=x&-x;yield b.bit_length()-1;x^=b

def linear_network(rows,offset=0):
    """Synthesize the row map using elimination; reject singular matrices."""
    n=len(rows);m=list(rows);ops=[]
    if any(not 0<x<1<<n for x in m):raise ValueError("row")
    def cx(a,b):
        m[b]^=m[a];ops.append(("CX",offset+a,offset+b))
    for j in range(n):
        choices=[i for i in range(j,n) if m[i]>>j&1]
        if not choices:raise ValueError("singular")
        i=min(choices,key=lambda i:(m[i].bit_count(),i))
        if i!=j:
            cx(i,j);cx(j,i);cx(i,j)
        for i in range(n):
            if i!=j and m[i]>>j&1:cx(j,i)
    if m!=[1<<i for i in range(n)]:raise ValueError("elimination")
    return tuple(reversed(ops))

def compile_bilinear_phase(T,row):
    """Full-rank scalar phase: one bank transform, n CZs, inverse transform."""
    n=len(T)
    if not 0<row<1<<n or any(len(r)!=n for r in T):raise ValueError("shape")
    rows=[sum(((row&x).bit_count()&1)<<j for j,x in enumerate(r)) for r in T]
    trans=[sum(((rows[j]>>i)&1)<<j for j in range(n)) for i in range(n)]
    options=[]
    for base,r in ((n,rows),(0,trans)):
        ops=linear_network(r,base)
        options.append(ops+tuple(("CZ",i,n+i) for i in range(n))+ops[::-1])
    return min(options,key=len)

class _Frame:
    def __init__(self,width,offset,terms,dual=False):
        self.w=width;self.offset=offset;self.dual=dual
        self.basis=[1<<i for i in range(width)];self.reps=list(terms);self.g=[]
    def _cx(self,i,j):
        if self.dual:i,j=j,i
        self.g.append(("CX",self.offset+i,self.offset+j))
    def pivot(self,i,p):
        u=self.reps[i]
        if not u>>p&1:raise ValueError("pivot")
        d=u^(1<<p)
        for j in bits(d):
            self._cx(j,p);self.basis[p]^=self.basis[j]
        self.reps=[v^(d if v>>p&1 else 0) for v in self.reps]
    def pick(self,i,remaining,rng,lookahead):
        u=self.reps[i]
        def cost(p):
            d=u^(1<<p)
            vals=[(self.reps[j]^(d if self.reps[j]>>p&1 else 0)).bit_count()-1 for j in remaining if j!=i]
            return sum(sorted(vals)[:lookahead]),sum(vals),rng.random()
        return min(bits(u),key=cost)
    def restore(self):
        for j in range(self.w):
            if not self.basis[j]>>j&1:
                i=next(i for i in range(j+1,self.w) if self.basis[i]>>j&1)
                for a,b in ((i,j),(j,i),(i,j)):
                    self._cx(a,b);self.basis[b]^=self.basis[a]
            for i in range(self.w):
                if i!=j and self.basis[i]>>j&1:
                    self._cx(j,i);self.basis[i]^=self.basis[j]
        if self.basis!=[1<<i for i in range(self.w)]:raise ValueError("frame restore")
    def drain(self):
        g=self.g;self.g=[];return g

def compile_shared(n,k,terms,*,policy="greedy",seed=0,lookahead=4):
    if not terms or not 1<=n<=64 or not 1<=k<=n or any(not(0<a<1<<n and 0<b<1<<n and 0<c<1<<k) for a,b,c in terms):raise ValueError("terms")
    if policy not in ("original","greedy","near","reverse"):raise ValueError("policy")
    rng=Random(seed);f=[_Frame(n,0,[t[0] for t in terms]),_Frame(n,n,[t[1] for t in terms]),_Frame(k,2*n,[t[2] for t in terms],True)]
    remaining=set(range(len(terms)));out=[]
    while remaining:
        if policy=="original":i=min(remaining)
        elif policy=="reverse":i=max(remaining)
        else:
            cost={j:sum(fr.reps[j].bit_count()-1 for fr in f) for j in remaining}
            m=min(cost.values());ids=sorted(j for j in remaining if cost[j]<=m+(policy=="near"))
            i=rng.choice(ids)
        piv=[]
        for fr in f:
            p=fr.pick(i,remaining,rng,lookahead);fr.pivot(i,p);piv.append(fr.offset+p);out.extend(fr.drain())
        out.append(("CCX",*piv));remaining.remove(i)
    for fr in f:fr.restore();out.extend(fr.drain())
    return tuple(out)

def line_routing_upper_bound(gates,n):
    """Fixed-placement swap-out/swap-back upper bound for CX/CZ only.
    No assertion about optimized routing or fault-tolerant physical overhead.
    """
    if any(op not in ("CX","CZ") or a==b or not(0<=a<2*n and 0<=b<2*n) for op,a,b in gates):raise ValueError("phase gates")
    positions=(list(range(2*n)),[2*i for i in range(n)]+[2*i+1 for i in range(n)])
    return {"logical_two_wire_gates":len(gates),"separate_banks_swaps":sum(2*(abs(positions[0][a]-positions[0][b])-1) for _,a,b in gates),
            "interleaved_banks_swaps":sum(2*(abs(positions[1][a]-positions[1][b])-1) for _,a,b in gates)}
