"""Bounded integer linear-circuit synthesis and independent symbolic replay.

Node IDs 0..n-1 are inputs; n is zero. Each following node is a scaled
previous node or sum of two previous nodes. No floating point is involved.
"""
from dataclasses import dataclass
from collections import Counter
from itertools import combinations

@dataclass(frozen=True)
class LinearCircuit:
    n:int
    nodes:tuple
    outputs:tuple
    def verify(self,w):
        import numpy as np
        if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=16384 or max(w.shape)>128:return False
        if type(self.n) is not int or self.n!=w.shape[1] or type(self.nodes) is not tuple or len(self.nodes)>16384 or type(self.outputs) is not tuple or len(self.outputs)!=w.shape[0]:return False
        n=self.n;rows=[tuple(int(i==j) for j in range(n)) for i in range(n)]+[(0,)*n]
        for node in self.nodes:
            if type(node) is not tuple or len(node)!=3:return False
            op,a,b=node
            if type(a) is not int or type(b) is not int or not 0<=a<len(rows):return False
            if op=='scale' and -128<=b<=127:r=tuple(x*b for x in rows[a])
            elif op=='add' and 0<=b<len(rows):r=tuple(x+y for x,y in zip(rows[a],rows[b]))
            else:return False
            if any(abs(x)>2**40 for x in r):return False
            rows.append(r)
        return all(type(i) is int and 0<=i<len(rows) and rows[i]==tuple(map(int,row)) for i,row in zip(self.outputs,w))
    @property
    def operations(self):return len(self.nodes)
    def apply(self,x):
        if type(x) not in (tuple,list) or len(x)!=self.n or any(type(v) is not int or v.bit_length()>64 for v in x):raise ValueError('circuit input')
        values=list(x)+[0]
        for op,a,b in self.nodes:values.append(values[a]*b if op=='scale' else values[a]+values[b])
        return tuple(values[i] for i in self.outputs)

def synthesize_linear(w,*,pair_budget=128):
    import numpy as np
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=16384 or max(w.shape)>128 or type(pair_budget) is not int or not 0<=pair_budget<=128:raise ValueError('circuit search budget')
    n=w.shape[1];nodes=[];intern={}
    def emit(op,a,b):
        if op=='add' and a>b:a,b=b,a
        key=(op,a,b)
        if key not in intern:intern[key]=n+1+len(nodes);nodes.append(key)
        return intern[key]
    terms=[]
    for row in w:
        terms.append(sorted(i if int(v)==1 else emit('scale',i,int(v)) for i,v in enumerate(row) if v))
    for _ in range(pair_budget):
        counts=Counter(p for row in terms for p in set(combinations(row,2)))
        if not counts:break
        pair,count=min(counts.items(),key=lambda z:(-z[1],z[0]))
        if count<2:break
        a,b=pair;new=emit('add',a,b)
        for row in terms:
            if a in row and b in row and (a!=b or row.count(a)>=2):row.remove(a);row.remove(b);row.append(new);row.sort()
    outs=[]
    for row in terms:
        if not row:outs.append(n);continue
        while len(row)>1:
            row=[emit('add',row[i],row[i+1]) if i+1<len(row) else row[i] for i in range(0,len(row),2)]
        outs.append(row[0])
    cert=LinearCircuit(n,tuple(nodes),tuple(outs))
    if not cert.verify(w):raise RuntimeError('independent circuit replay failed')
    return cert

def compose_linear_chain(weights):
    """Compile a bounded exact integer chain by composing coefficient maps.

    No nonlinear, bias or floating-point reassociation is admitted.
    """
    import numpy as np
    if type(weights) not in (tuple,list) or not 1<=len(weights)<=8 or any(type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=4096 or max(w.shape)>64 for w in weights) or any(a.shape[0]!=b.shape[1] for a,b in zip(weights,weights[1:])):raise ValueError('chain budget')
    total=weights[0].astype(object)
    for w in weights[1:]:total=w.astype(object)@total
    if any(not -128<=x<=127 for x in total.flat):return None
    target=np.asarray(total,dtype=np.int8);c=synthesize_linear(target)
    # Independent end-to-end basis replay through each original operation.
    for j in range(c.n):
        v=tuple(int(i==j) for i in range(c.n));expected=v
        for w in weights:expected=tuple(sum(int(a)*b for a,b in zip(row,expected)) for row in w)
        if c.apply(v)!=expected:raise RuntimeError('chain proof failed')
    return c
