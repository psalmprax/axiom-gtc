"""Bounded multivariate integer polynomial DAG synthesis with symbolic replay."""
from dataclasses import dataclass

def _source(n,polynomials):
    if type(n) is not int or not 1<=n<=8 or type(polynomials) is not tuple or not 1<=len(polynomials)<=32:raise ValueError('polynomial domain')
    out=[]
    for p in polynomials:
        if type(p) is not tuple or len(p)>128:raise ValueError('polynomial terms')
        terms={}
        for term in p:
            if type(term) is not tuple or len(term)!=2:raise ValueError('polynomial term')
            e,c=term
            if type(e) is not tuple or len(e)!=n or any(type(i) is not int or i<0 for i in e) or sum(e)>8 or type(c) is not int or not c or c.bit_length()>32 or e in terms:raise ValueError('polynomial coefficient')
            terms[e]=c
        out.append(terms)
    return out

@dataclass(frozen=True)
class PolynomialCircuit:
    n:int
    nodes:tuple
    outputs:tuple
    @property
    def operations(self):return sum(op!='const' for op,_,_ in self.nodes)
    def verify(self,polynomials):
        try:expected=_source(self.n,polynomials)
        except ValueError:return False
        if type(self.nodes) is not tuple or len(self.nodes)>4096 or type(self.outputs) is not tuple or len(self.outputs)!=len(expected):return False
        zero=(0,)*self.n
        values=[{tuple(int(i==j) for j in range(self.n)):1} for i in range(self.n)]
        for node in self.nodes:
            if type(node) is not tuple or len(node)!=3:return False
            op,a,b=node
            if type(a) is not int or type(b) is not int:return False
            if op=='const' and a.bit_length()<=32 and b==0:v={zero:a} if a else {}
            elif op in ('add','mul') and 0<=a<len(values) and 0<=b<len(values):
                p,q=values[a],values[b];v={}
                if op=='add':
                    v=dict(p)
                    for e,c in q.items():v[e]=v.get(e,0)+c
                else:
                    if len(p)*len(q)>65536:return False
                    for e,c in p.items():
                        for d,z in q.items():
                            k=tuple(x+y for x,y in zip(e,d))
                            if sum(k)>8:return False
                            v[k]=v.get(k,0)+c*z
                v={e:c for e,c in v.items() if c}
                if len(v)>1024 or any(c.bit_length()>64 for c in v.values()):return False
            else:return False
            values.append(v)
        return all(type(i) is int and 0<=i<len(values) and values[i]==p for i,p in zip(self.outputs,expected))
    def apply(self,x):
        if type(x) not in (tuple,list) or len(x)!=self.n or any(type(a) is not int or a.bit_length()>32 for a in x):raise ValueError('polynomial input')
        z=list(x)
        for op,a,b in self.nodes:z.append(a if op=='const' else z[a]+z[b] if op=='add' else z[a]*z[b])
        return tuple(z[i] for i in self.outputs)

def synthesize_polynomials(n,polynomials,*,max_orders=12):
    from itertools import permutations,islice
    if type(max_orders) is not int or not 1<=max_orders<=32:raise ValueError('ordering budget')
    source=_source(n,polynomials)
    def build(order):
        nodes=[];intern={}
        def emit(op,a,b):
            if op!='const' and a>b:a,b=b,a
            key=(op,a,b)
            if key not in intern:intern[key]=n+len(nodes);nodes.append(key)
            return intern[key]
        def const(c):return emit('const',c,0)
        def mul(a,b):
            if a==const(1):return b
            if b==const(1):return a
            if a==const(0) or b==const(0):return const(0)
            return emit('mul',a,b)
        def add(a,b):
            if a==const(0):return b
            if b==const(0):return a
            return emit('add',a,b)
        def power(i,k):
            if not k:return const(1)
            if k==1:return i
            a=power(i,k//2);z=mul(a,a)
            return mul(z,i) if k%2 else z
        def direct(p):
            ans=const(0)
            for e,c in sorted(p.items()):
                z=const(c)
                for i,k in enumerate(e):
                    if k:z=mul(z,power(i,k))
                ans=add(ans,z)
            return ans
        def nested(p,depth):
            if not p:return const(0)
            if depth==n:return const(next(iter(p.values())))
            i=order[depth];groups={}
            for e,c in p.items():
                k=e[i];d=e[:i]+(0,)+e[i+1:];groups.setdefault(k,{})[d]=c
            last=max(groups);z=nested(groups[last],depth+1)
            for k in sorted(groups,reverse=True)[1:]:
                z=add(mul(z,power(i,last-k)),nested(groups[k],depth+1));last=k
            return mul(z,power(i,last)) if last else z
        outs=tuple(nested(p,0) if order is not None else direct(p) for p in source)
        return PolynomialCircuit(n,tuple(nodes),outs)
    routes=[build(None)]+[build(order) for order in islice(permutations(range(n)),max_orders)]
    valid=[c for c in routes if c.verify(polynomials)]
    if not valid:raise ValueError('no certified polynomial route')
    return min(valid,key=lambda c:(c.operations,len(c.nodes)))
