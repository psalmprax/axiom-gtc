"""Independent exact checker for the quadratic Gauss elimination transcript.

Uses a dictionary of explicit unordered quadratic monomials instead of the
executor's bitset updates, and reconstructs every Clifford parity/product
from Boolean algebra. Every elimination's local parity sums are justified by
exhaustively checked finite identities over aggregate bits below.
"""
from collections import defaultdict
from itertools import combinations


def verify_local_identities():
    p=((1,0),(0,1),(-1,0),(0,-1))
    def add(a,b):return a[0]+b[0],a[1]+b[1]
    def mul(a,b):return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]
    for a in (1,3):
        for L in (0,1):
            left=add((1,0),p[(a+2*L)%4]);right=mul(add((1,0),p[a]),p[(-a*L)%4])
            if left!=right:return False
    for a in (0,2):
        for b in range(4):
            for L in (0,1):
                for M in (0,1):
                    left=(0,0)
                    for x in (0,1):
                        for y in (0,1):left=add(left,p[(a*x+2*x*(L^y)+b*y+2*y*M)%4])
                    y=L^(a//2);right=tuple(2*v for v in p[(b*y+2*y*M)%4])
                    if left!=right:return False
        for L in (0,1):
            if add((1,0),p[(a+2*L)%4])!=((2,0) if L==a//2 else (0,0)):return False
    return True


def verify_quadratic_certificate(n,terms,events,scalar_expected,constraints_expected,odds_expected,twos_expected,cap):
    if not verify_local_identities():return False,0
    live=set(range(n));linear=defaultdict(int);parameters=defaultdict(int);edges=set();neighbors=defaultdict(set);scalar=[];constraints=[];odd=[0,0];twos=0;work=0
    class Budget(Exception):pass
    def charge(k=1):
        nonlocal work
        work+=k
        if work>cap:raise Budget()
    def indices(mask):
        out=[]
        while mask:
            bit=mask&-mask;mask^=bit;out.append(bit.bit_length()-1)
        return out
    def edge(i,j):
        charge()
        if i==j:linear[i]=(linear[i]+2)%4;return
        key=(min(i,j),max(i,j))
        if key in edges:edges.remove(key);neighbors[i].remove(j);neighbors[j].remove(i)
        else:edges.add(key);neighbors[i].add(j);neighbors[j].add(i)
    def parity(k,g,p,b):
        k%=8
        if not k:return
        if k%2:raise ValueError('non-Clifford parity')
        ss=indices(g);charge(len(ss)+1)
        if any(i not in live for i in ss):raise ValueError('dead variable')
        if p or b:scalar.append((k,((p,b),)))
        a=k//2
        for i in ss:
            linear[i]=(linear[i]+a*(1-2*b))%4
            if a%2:parameters[i]^=p
        if a%2:
            for i,j in combinations(ss,2):edge(i,j)
    def product(g,p,b,h,q,c):
        ss,tt=indices(g),indices(h);charge(len(ss)+len(tt)+1)
        if not set(ss+tt)<=live:raise ValueError('dead variable')
        if (p or b) and (q or c):scalar.append((4,((p,b),(q,c))))
        for i in ss:linear[i]=(linear[i]+2*c)%4;parameters[i]^=q
        for j in tt:linear[j]=(linear[j]+2*b)%4;parameters[j]^=p
        for i in ss:
            for j in tt:edge(i,j)
    def row(i):
        return sum(1<<j for j in neighbors[i])
    def remove(i):
        live.remove(i);nn=neighbors.pop(i,set());charge(len(nn)+1)
        for j in nn:edges.remove((min(i,j),max(i,j)));neighbors[j].remove(i)
        linear.pop(i,None);parameters.pop(i,None)
    try:
        for k,ops in terms:
            if not any(g for g,_,_ in ops):scalar.append((k,tuple((p,b) for _,p,b in ops)))
            elif len(ops)==1:parity(k,*ops[0])
            elif len(ops)==2 and k%8==4:product(*ops[0],*ops[1])
            else:return False,work
        for ev in events:
            typ,i,*rest=ev
            if i not in live:return False,work
            a,u,g=linear[i],parameters[i],row(i)
            if typ=='odd':
                if not a%2 or tuple(rest)!=(a,u,g):return False,work
                odd[0 if a==1 else 1]+=1;remove(i);parity(-2*a,g,u,0)
            elif typ=='pair':
                j,*data=rest
                if j not in live or a%2 or not (g>>j&1):return False,work
                aj,uj,h=linear[j],parameters[j],row(j)^(1<<i);g^=1<<j
                if tuple(data)!=(a,u,g,aj,uj,h):return False,work
                twos+=1;remove(i);remove(j);parity(2*aj,g,u,a//2);product(g,u,a//2,h,uj,0)
            elif typ=='isolated':
                if g or a%2 or tuple(rest)!=(a,u):return False,work
                twos+=1;remove(i);constraints.append((u,a//2))
            else:return False,work
        if live or edges or tuple(odd)!=tuple(odds_expected) or twos!=twos_expected or tuple(constraints)!=tuple(tuple(x) for x in constraints_expected):return False,work
        # Independent normalization of residual symbolic monomials.
        def canon(ts):
            d={}
            for k,ops in ts:
                terms=tuple(sorted(set(tuple(x) for x in ops)))
                if any((p==0 and b==0) or (p,b^1) in terms for p,b in terms):continue
                terms=tuple((p,b) for p,b in terms if p or not b)
                d[terms]=(d.get(terms,0)+k)%8
            return {k:v for k,v in d.items() if v}
        return canon(scalar)==canon(scalar_expected),work
    except (Budget,ValueError,TypeError,KeyError,IndexError):return False,work
