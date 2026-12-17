"""Bounded equality saturation over exact integer polynomial expressions.

Enumerate equivalent rewrites in a shared expression set; extract minimum
tree cost. Independent polynomial expansion checks every admitted identity.
This is a bounded expression-set saturation, not a general e-graph engine.
"""
from collections import deque
from dataclasses import dataclass
def _validate(t,n,depth=0):
    if depth>16 or type(t) is not tuple or len(t)<2:raise ValueError('expression')
    if t[0]=='var' and len(t)==2 and type(t[1]) is int and 0<=t[1]<n:return
    if t[0]=='const' and len(t)==2 and type(t[1]) is int and t[1].bit_length()<=32:return
    if t[0] in ('add','mul') and len(t)==3:
        _validate(t[1],n,depth+1);_validate(t[2],n,depth+1);return
    raise ValueError('expression')
def polynomial(t,n):
    _validate(t,n)
    def expand(t):
        op=t[0]
        if op=='const':return {(0,)*n:t[1]} if t[1] else {}
        if op=='var':return {tuple(int(i==t[1]) for i in range(n)):1}
        a,b=expand(t[1]),expand(t[2]);z={}
        if op=='add':
            z=dict(a)
            for k,v in b.items():z[k]=z.get(k,0)+v
        else:
            if len(a)*len(b)>65536:raise ValueError('polynomial product budget')
            for k,v in a.items():
                for j,w in b.items():
                    e=tuple(x+y for x,y in zip(k,j))
                    if sum(e)>16:raise ValueError('degree budget')
                    z[e]=z.get(e,0)+v*w
        if len(z)>1024 or any(v.bit_length()>128 for v in z.values()):raise ValueError('polynomial budget')
        return {k:v for k,v in z.items() if v}
    return expand(t)
def cost(t):return 0 if len(t)==2 else 1+cost(t[1])+cost(t[2])
def rewrites(t):
    if len(t)==2:return
    op,a,b=t;zero=('const',0);one=('const',1)
    yield (op,b,a)
    if a[0]==op:yield (op,a[1],(op,a[2],b))
    if b[0]==op:yield (op,(op,a,b[1]),b[2])
    if a[0]==b[0]=='const':
        yield ('const',a[1]+b[1] if op=='add' else a[1]*b[1])
    if op=='add':
        if a==zero:yield b
        if b==zero:yield a
        if a==b:yield ('mul',('const',2),a)
        if a[0]==b[0]=='mul':
            for i,j in ((1,1),(1,2),(2,1),(2,2)):
                if a[i]==b[j]:yield ('mul',a[i],('add',a[3-i],b[3-j]))
    else:
        if a==zero or b==zero:yield zero
        if a==one:yield b
        if b==one:yield a
        if b[0]=='add':yield ('add',('mul',a,b[1]),('mul',a,b[2]))
        if a[0]=='add':yield ('add',('mul',a[1],b),('mul',a[2],b))
    for x in rewrites(a):yield (op,x,b)
    for x in rewrites(b):yield (op,a,x)
@dataclass(frozen=True)
class RewriteResult:
    expression:tuple
    explored:int
    original_cost:int
    optimized_cost:int
    def verify(self,original,n):
        return polynomial(original,n)==polynomial(self.expression,n)
def optimize(expression,n,*,budget=512):
    if type(n) is not int or not 1<=n<=8 or type(budget) is not int or not 1<=budget<=4096:raise ValueError('search budget')
    target=polynomial(expression,n);initial=cost(expression)
    if initial>64:raise ValueError('expression work budget')
    seen={expression};queue=deque([expression]);best=expression
    while queue and len(seen)<budget:
        t=queue.popleft()
        for u in rewrites(t):
            if u in seen or cost(u)>min(128,initial*2+8):continue
            try:
                if polynomial(u,n)!=target:continue
            except ValueError:continue
            seen.add(u);queue.append(u)
            if (cost(u),repr(u))<(cost(best),repr(best)):best=u
            if len(seen)>=budget:break
    return RewriteResult(best,len(seen),initial,cost(best))
