"""Opt-in verified constructive-proof recurrence and persistent research memory.

No learned output is accepted without the independent existing typed checker.
Persistent memory is trained separately; inference does not mutate it by default.
"""
import hashlib,itertools,json,os,tempfile
from pathlib import Path
from functools import lru_cache
import stem_theorem_search as t

SCHEMA='stem-verified-proof-memory-v1'
CHECKER_SHA=hashlib.sha256(Path(t.__file__).read_bytes()).hexdigest()
ATOMS=tuple(t.ATOMS)
MAX_ENTRIES=20000

def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def tuples(x):return tuple(tuples(y) for y in x) if isinstance(x,list) else x

def formula(f,depth=0):
    if depth>64:return False
    if isinstance(f,str):return f in (*ATOMS,t.FALSE)
    return isinstance(f,tuple) and len(f)==3 and f[0] in ('I','A','O') and formula(f[1],depth+1) and formula(f[2],depth+1)

def valid_term(p,depth=0):
    if depth>128 or not isinstance(p,tuple) or not p:return False
    op=p[0];r=lambda x:valid_term(x,depth+1)
    if op=='h':return len(p)==2 and type(p[1]) is int and p[1]>=0
    if op in ('lam','inr','absurd'):return len(p)==3 and formula(p[1]) and r(p[2])
    if op=='inl':return len(p)==3 and r(p[1]) and formula(p[2])
    if op in ('fst','snd'):return len(p)==2 and r(p[1])
    if op in ('pair','app','let'):return len(p)==3 and r(p[1]) and r(p[2])
    if op=='case':return len(p)==4 and all(map(r,p[1:]))
    return False

def verify(ctx,g,p):
    try:return formula(g) and all(map(formula,ctx)) and valid_term(p) and t.infer(p,ctx)==g
    except (ValueError,TypeError,IndexError,RecursionError):return False

def rename(f,m):return m.get(f,f) if isinstance(f,str) else (f[0],rename(f[1],m),rename(f[2],m))

def remap(p,m,indices,target_len=None):
    op=p[0];r=lambda x,ix=indices:remap(x,m,ix,target_len);f=lambda x:rename(x,m)
    if op=='h':return op,indices[p[1]] if p[1]<len(indices) else p[1]+(0 if target_len is None else target_len-len(indices))
    if op in ('lam','inr','absurd'):return op,f(p[1]),r(p[2])
    if op=='inl':return op,r(p[1]),f(p[2])
    if op=='case':return op,r(p[1]),r(p[2]),r(p[3])
    return (op,)+tuple(r(x) for x in p[1:])

@lru_cache(maxsize=16384)
def shape(f):return 'F' if f==t.FALSE else 'v' if isinstance(f,str) else (f[0],shape(f[1]),shape(f[2]))
@lru_cache(maxsize=8192)
def canonical(ctx,g):
    """Canonical alpha/context multiset, preserving explicit hypothesis index map."""
    best=None
    for perm in itertools.permutations(ATOMS):
        m=dict(zip(ATOMS,perm));c=tuple(rename(h,m) for h in ctx);gv=rename(g,m)
        order=tuple(sorted(range(len(c)),key=lambda i:repr(c[i])));cv=tuple(c[i] for i in order)
        key=repr((cv,gv))
        if best is None or key<best[0]:best=(key,cv,gv,m,order)
    return best

def truth(f,a):
    if isinstance(f,str):return False if f==t.FALSE else a[f]
    x,y=truth(f[1],a),truth(f[2],a)
    return (not x or y) if f[0]=='I' else (x and y) if f[0]=='A' else (x or y)
def check_counterexample(g,a):
    return formula(g) and isinstance(a,dict) and set(a)==set(ATOMS) and all(type(v) is bool for v in a.values()) and not truth(g,a)
def find_counterexample(g):
    for bits in itertools.product((False,True),repeat=len(ATOMS)):
        a=dict(zip(ATOMS,bits))
        if check_counterexample(g,a):return a
    return None

def used_indices(p,n):
    op=p[0]
    if op=='h':return {p[1]} if p[1]<n else set()
    children=p[2:] if op in ('lam','inr','absurd') else p[1:2] if op=='inl' else p[1:]
    return set().union(*(used_indices(x,n) for x in children))

class VerifiedMemory:
    def __init__(self):self._proofs={};self._counter={};self._counter_shapes=set();self._index=None
    @property
    def entries(self):return len(self._proofs)+len(self._counter)
    def _insert(self,ctx,g,p):
        if not verify(ctx,g,p):raise ValueError('invalid proof')
        keep=sorted(used_indices(p,len(ctx)))
        if len(keep)!=len(ctx):
            ix=tuple(keep.index(i) if i in keep else -1 for i in range(len(ctx)));p=remap(p,{},ix,len(keep));ctx=tuple(ctx[i] for i in keep)
            if not verify(ctx,g,p):raise ValueError('invalid premise reduction')
        key,c,gv,m,order=canonical(ctx,g);ix=tuple(order.index(i) for i in range(len(order)));pc=remap(p,m,ix)
        if not verify(c,gv,pc):raise ValueError('renaming changed proof type')
        if key not in self._proofs and self.entries<MAX_ENTRIES:
            self._proofs[key]=(c,gv,pc);self._index=None
    def admit(self,goal,proof):
        if not verify((),goal,proof):raise ValueError('invalid root proof')
        def visit(p,ctx):
            g=t.infer(p,ctx);self._insert(ctx,g,p);op=p[0]
            if op=='lam':visit(p[2],ctx+(p[1],))
            elif op=='let':visit(p[1],ctx);visit(p[2],ctx+(t.infer(p[1],ctx),))
            elif op=='case':
                visit(p[1],ctx);h=t.infer(p[1],ctx);visit(p[2],ctx+(h[1],));visit(p[3],ctx+(h[2],))
            elif op in ('pair','app'):visit(p[1],ctx);visit(p[2],ctx)
            elif op in ('fst','snd','inl'):visit(p[1],ctx)
            elif op in ('inr','absurd'):visit(p[2],ctx)
        visit(proof,())
    def prepare(self):
        """Compile alpha-invariant premise templates once, never against test goals."""
        if self._index is not None:return sum(map(len,self._index.values()))
        index={}
        for c,gv,pc in self._proofs.values():
            if pc[0]=='h':continue
            for perm in itertools.permutations(ATOMS):
                m=dict(zip(ATOMS,perm));goal=rename(gv,m);premises=tuple(rename(h,m) for h in c)
                p=remap(pc,m,tuple(range(len(c))));index.setdefault(goal,set()).add((premises,p))
        # Shorter premise sets and proof representations first, deterministic ties.
        self._index={g:tuple(sorted(values,key=lambda v:(len(v[0]),len(repr(v[1])),repr(v)))) for g,values in index.items()}
        return sum(map(len,self._index.values()))
    def lookup(self,ctx,g):
        if g in ctx or t.FALSE in ctx:return None
        if self._index is None:self.prepare()
        candidates=self._index.get(g)
        if candidates is None:return None
        pos={}
        for i,h in enumerate(ctx):pos.setdefault(h,i)
        for c,pc in candidates[:64]:
            if not all(h in pos for h in c):continue
            indices=tuple(pos[h] for h in c);p=remap(pc,{},indices,len(ctx))
            if t.infer(p,ctx)!=g:raise ValueError('invalid weakened replay')
            return p
        return None
    def admit_counterexample(self,g,a):
        if not check_counterexample(g,a):raise ValueError('invalid counterexample')
        key,_,gv,m,_=canonical((),g);ac={m[k]:v for k,v in a.items()}
        if not check_counterexample(gv,ac):raise ValueError('invalid renamed counterexample')
        if key not in self._counter and self.entries<MAX_ENTRIES:self._counter[key]=(gv,ac);self._counter_shapes.add(shape(gv))
    def counterexample(self,g):
        if shape(g) not in self._counter_shapes:return None
        key,_,_,m,_=canonical((),g);entry=self._counter.get(key)
        if not entry:return None
        a={k:entry[1][v] for k,v in m.items()}
        if not check_counterexample(g,a):raise ValueError('invalid counterexample replay')
        return a
    def root_keys(self):return frozenset(k for k,(ctx,_,_) in self._proofs.items() if not ctx)|frozenset(self._counter)
    def save(self,path):
        data={'schema':SCHEMA,'checker_sha256':CHECKER_SHA,'proofs':[self._proofs[k] for k in sorted(self._proofs)],'counterexamples':[self._counter[k] for k in sorted(self._counter)]}
        obj={'data':data,'sha256':digest(data)};path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.proofmemory-')
        try:
            with os.fdopen(fd,'w') as f:json.dump(obj,f,separators=(',',':'))
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    @classmethod
    def load(cls,path):
        path=Path(path)
        if path.stat().st_size>64*1024*1024:raise ValueError('oversize memory')
        obj=json.loads(path.read_text());data=obj['data']
        if obj['sha256']!=digest(data) or data['schema']!=SCHEMA or data['checker_sha256']!=CHECKER_SHA:raise ValueError('memory digest/version mismatch')
        if len(data['proofs'])+len(data['counterexamples'])>MAX_ENTRIES:raise ValueError('memory capacity exceeded')
        mem=cls()
        for c,g,p in data['proofs']:mem._insert(tuples(c),tuples(g),tuples(p))
        for g,a in data['counterexamples']:mem.admit_counterexample(tuples(g),a)
        return mem

def solve(goal,rank=None,memory=None,cap=128,learn=False,recurrent=True,negative_check=True):
    """Independent acceptance, explicit node cap and abstention; no holdout writes by default."""
    if not formula(goal) or type(cap) is not int or cap<1:raise ValueError('invalid input')
    if learn and memory is None:raise ValueError('learning requires memory')
    nodes=hits=local_hits=0;local={}
    def go(ctx,g,depth,path):
        nonlocal nodes,hits,local_hits
        key=(ctx,g)
        if depth<=0 or key in path or len(ctx)>t.MAX_CONTEXT or nodes>=cap:return None
        nodes+=1
        if recurrent and key in local:local_hits+=1;return local[key]
        if memory is not None:
            p=memory.lookup(ctx,g)
            if p is not None:hits+=1;return p
        aa=t.actions(ctx,g);aa=rank(ctx,g,aa) if rank is not None else aa
        path=path|{key}
        def sub(c,h):return go(c,h,depth-1,path)
        for op,i in aa:
            p=None
            if op=='exact':p=('h',i)
            elif op=='false':p=('absurd',g,('h',i))
            elif op=='intro':
                u=sub(ctx+(g[1],),g[2]);p=('lam',g[1],u) if u else None
            elif op=='split':
                u=sub(ctx,g[1]);v=sub(ctx,g[2]) if u else None;p=('pair',u,v) if v else None
            elif op=='apply':
                u=sub(ctx,ctx[i][1]);p=('app',('h',i),u) if u else None
            elif op=='expand':
                h=ctx[i];u=sub(ctx+(h[1],h[2]),g);p=('let',('fst',('h',i)),('let',('snd',('h',i)),u)) if u else None
            elif op=='derive':
                h=ctx[i];u=sub(ctx+(h[2],),g);p=('let',('app',('h',i),('h',ctx.index(h[1]))),u) if u else None
            elif op=='cases':
                h=ctx[i];u=sub(ctx+(h[1],),g);v=sub(ctx+(h[2],),g) if u else None;p=('case',('h',i),u,v) if v else None
            elif op in ('left','right'):
                u=sub(ctx,g[1 if op=='left' else 2]);p=(('inl',u,g[2]) if op=='left' else ('inr',g[1],u)) if u else None
            if p is not None:
                if recurrent:
                    if t.infer(p,ctx)!=g:raise ValueError('invalid local proof')
                    local[key]=p
                return p
            if nodes>=cap:break
        return None
    a=memory.counterexample(goal) if memory is not None else None
    if a is not None:hits+=1
    elif negative_check:a=find_counterexample(goal)
    p=None if a is not None else go((),goal,t.DEPTH,set())
    status='refuted' if a is not None else 'proved' if p is not None else 'abstain'
    if p is not None and not verify((),goal,p):raise ValueError('invalid final proof')
    if a is not None and not check_counterexample(goal,a):raise ValueError('invalid final counterexample')
    if learn:
        if p is not None:memory.admit(goal,p)
        if a is not None:memory.admit_counterexample(goal,a)
    return {'status':status,'proof':p,'counterexample':a,'nodes':nodes,'memory_hits':hits,'local_hits':local_hits,'verified':status!='abstain'}
