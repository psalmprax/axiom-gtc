"""Quantum-native connected-support factorization of character phase polynomials.

Every proposed factor graph is exactly expanded over integer coefficients and
checked against the original character polynomial. No floating-point identity
search, division by trig factors, tensor truncation or changed model weights.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import gcd
from pathlib import Path
import ctypes as C
import hashlib,json,random
import numpy as np
from .continuum_phase_features import compile_features
from .continuum_phase_dag import compile_dag

MAX_TERMS=65536
MAX_DEGREE=4096

def clean(p):
    p={m:int(c) for m,c in p.items() if c}
    if len(p)>MAX_TERMS:raise ValueError('certificate term cap')
    return p

def product(a,b):
    if len(a)*len(b)>MAX_TERMS*8:raise ValueError('certificate expansion cap')
    r=defaultdict(int)
    for x,c in a.items():
        for y,d in b.items():
            k=tuple(sorted(x+y))
            if len(k)>MAX_DEGREE:raise ValueError('certificate degree cap')
            r[k]+=c*d
    return clean(r)

def polys_from_plan(plan):
    if hasattr(plan,"polynomials"):return tuple(clean(p) for p in plan.polynomials)
    paths=[()]
    for p,v in plan.nodes:paths.append(tuple(sorted(paths[p]+(v,))))
    polys=[defaultdict(int) for _ in plan.observables]
    for e,o,c in plan.terms:polys[o][paths[e]]+=c
    return tuple(clean(p) for p in polys)

def _components(plan,x,z):
    # Active phase generators are exactly those anticommute with the readout.
    groups=[]
    for m,k in zip(plan.masks,plan.angle_ids):
        if not (m&x).bit_count()%2:continue
        connected=[g for g in groups if g[0]&m];support=m;atoms=[(m,k)]
        for g in connected:support|=g[0];atoms.extend(g[1]);groups.remove(g)
        groups.append((support,atoms))
    used=0;factors=[]
    for support,atoms in groups:
        used|=support
        masks,ids=map(tuple,zip(*atoms))
        nodes,terms,_=compile_features(plan.n,masks,((x&support,z&support),),angle_ids=ids)
        paths=[()]
        for p,v in nodes:paths.append(tuple(sorted(paths[p]+(v,))))
        poly=defaultdict(int)
        for e,o,c in terms:poly[paths[e]]+=c
        factors.append(clean(poly))
    if z&~used:return ({},)
    return tuple(factors)

def _const(k):return ('c',int(k))
def _var(k):return ('v',int(k))
def _expr(op,args):
    flat=[];c=1 if op=='m' else 0
    for a in args:
        if a[0]==op:flat.extend(a[1]);continue
        if a[0]=='c':
            c=c*a[1] if op=='m' else c+a[1];continue
        flat.append(a)
    if op=='m' and not c:return _const(0)
    if c!=(1 if op=='m' else 0):flat.append(_const(c))
    if not flat:return _const(c)
    if len(flat)==1:return flat[0]
    return op,tuple(sorted(flat))

def _mono(m,c=1):return _expr('m',[_const(c),*map(_var,m)])
def _inter(a,b):return tuple(sorted((Counter(a)&Counter(b)).elements()))
def _remove(a,b):return tuple(sorted((Counter(a)-Counter(b)).elements()))
def _pkey(p):return tuple(sorted(p.items()))

@lru_cache(maxsize=16384)
def _fact_expr(key,style):
    p=dict(key)
    if not p:return _const(0)
    if len(p)==1:return _mono(*next(iter(p.items())))
    common=next(iter(p))
    for k in p:common=_inter(common,k)
    divisor=0
    for c in p.values():divisor=gcd(divisor,abs(c))
    if next(iter(p.values()))<0 and all(c<0 for c in p.values()):divisor=-divisor
    if common or abs(divisor)>1 or divisor<0:
        q={_remove(k,common):c//divisor for k,c in p.items()}
        return _expr('m',[_mono(common,divisor),_fact_expr(_pkey(q),style)])
    if style=='expanded':return _expr('a',[_mono(k,c) for k,c in p.items()])
    candidates=set(_inter(a,b) for a,b in combinations(p,2));candidates.discard(())
    best=None
    for f in candidates:
        selected=[k for k in p if _inter(k,f)==f]
        if len(selected)<2 or len(selected)==len(p):continue
        saving=(len(selected)-1)*len(f)
        rank=(saving,len(selected),len(f),f) if style=='gain' else (len(selected),saving,-len(f),f)
        if best is None or rank>best[0]:best=(rank,f,selected)
    if best is None:return _expr('a',[_mono(k,c) for k,c in p.items()])
    _,f,selected=best;a={_remove(k,f):p[k] for k in selected};b={k:c for k,c in p.items() if k not in selected}
    return _expr('a',[_expr('m',[_mono(f),_fact_expr(_pkey(a),style)]),_fact_expr(_pkey(b),style)])

def lower(outputs,nbase,*,seed=0,policy=0):
    # Global pair sharing over all associative products, including products of
    # factored polynomials. Hash-consed add/multiply graph, explicit constants.
    rng=random.Random(seed);products={}
    def collect(e):
        op=e[0]
        if op in ('m','a'):
            if op=='m':products.setdefault(e,list(e[1]))
            for a in e[1]:collect(a)
    for e in outputs:collect(e)
    while any(len(v)>1 for v in products.values()):
        freq=Counter()
        for v in products.values():
            if len(v)<2:continue
            cnt=Counter(v);keys=sorted(cnt)
            for i,a in enumerate(keys):
                if cnt[a]>=2:freq[a,a]+=cnt[a]//2
                for b in keys[i+1:]:freq[a,b]+=min(cnt[a],cnt[b])
        if not freq:raise ArithmeticError('product scheduling')
        ordered=sorted(freq,key=lambda p:(-freq[p],p))
        if not seed:a,b=ordered[0]
        elif policy==0:
            tied=[p for p in ordered if freq[p]==freq[ordered[0]]];a,b=rng.choice(tied)
        elif policy==1:
            pool=[p for p in ordered[:8] if freq[p]>=max(1,freq[ordered[0]]-1)];a,b=rng.choice(pool)
        else:
            distinct=Counter()
            for v in products.values():
                cnt=Counter(v)
                for p in freq:
                    a,b=p
                    if cnt[a] and cnt[b] and (a!=b or cnt[a]>=2):distinct[p]+=1
            top=max((freq[p]+distinct[p],freq[p]) for p in freq);a,b=rng.choice([p for p in ordered if (freq[p]+distinct[p],freq[p])==top])
        node=('b',a,b)
        for e,v in products.items():
            cnt=Counter(v);n=cnt[a]//2 if a==b else min(cnt[a],cnt[b])
            if n:cnt[a]-=n;cnt[b]-=n;cnt[node]+=n;products[e]=sorted(cnt.elements())
    ops=[];cache={}
    def emit(e):
        if e in cache:return cache[e]
        op=e[0]
        if op=='v':return e[1]
        if op=='m':return emit(products[e][0])
        if op=='c':row=('c',e[1],0)
        elif op=='b':row=('m',emit(e[1]),emit(e[2]))
        elif op=='a':
            vals=list(map(emit,e[1]));i=vals[0]
            for j in vals[1:]:
                row=('a',i,j);k=('node',row)
                if k not in cache:cache[k]=nbase+len(ops);ops.append(row)
                i=cache[k]
            cache[e]=i;return i
        else:raise ArithmeticError('expression opcode')
        key=('node',row)
        if key not in cache:cache[key]=nbase+len(ops);ops.append(row)
        cache[e]=cache[key];return cache[e]
    ends=tuple(emit(e) for e in outputs);return tuple(ops),ends

def verify_graph(plan,ops,ends):
    nbase=2*plan.angle_count;values=[{(i,):1} for i in range(nbase)]
    for op,a,b in ops:
        if op=='c':p={():a} if a else {}
        else:
            if min(a,b)<0 or max(a,b)>=len(values):raise ArithmeticError('invalid graph edge')
            if op=='m':p=product(values[a],values[b])
            elif op=='a':
                p=defaultdict(int,values[a])
                for k,v in values[b].items():p[k]+=v
                p=clean(p)
            else:raise ArithmeticError('opcode')
        values.append(p)
    if len(ends)!=len(plan.observables) or any(type(i) is not int or not 0<=i<len(values) for i in ends):raise ArithmeticError('output indices')
    if tuple(values[i] for i in ends)!=polys_from_plan(plan):raise ArithmeticError('integer polynomial certificate mismatch')
    return True

def baseline_graph(plan):
    """Same historical product DAG, represented in general graph format."""
    nodes,terms=compile_dag(plan);n=2*plan.angle_count
    ops=[('c',1,0)];mapping=[n]+list(range(n))
    def add(row):
        k=n+len(ops);ops.append(row);return k
    for a,b in nodes:mapping.append(add(('m',mapping[a],mapping[b])))
    outs=[[] for _ in plan.observables];const={1:n}
    for e,o,c in terms:
        if c==1:v=mapping[e]
        else:
            if c not in const:const[c]=add(('c',c,0))
            v=add(('m',const[c],mapping[e]))
        outs[o].append(v)
    ends=[]
    for a in outs:
        if not a:ends.append(add(('c',0,0)));continue
        v=a[0]
        for j in a[1:]:v=add(('a',v,j))
        ends.append(v)
    verify_graph(plan,ops,ends)
    return tuple(ops),tuple(ends)

def compile_factor_graph(plan,*,include_baseline=True):
    expanded=polys_from_plan(plan);components=[];valid=True
    for j,(x,z) in enumerate(plan.observables):
        fs=_components(plan,x,z);actual={():1}
        for f in fs:actual=product(actual,f)
        if actual!=expanded[j]:valid=False
        components.append(fs)
    candidates=[]
    for family,polys in [('raw',tuple((p,) for p in expanded)),('components',components)]:
        if family=='components' and not valid:continue
        for style in ('expanded','gain','frequency'):
            expr=tuple(_expr('m',[_fact_expr(_pkey(p),style) for p in fs]) for fs in polys)
            ops,ends=lower(expr,2*plan.angle_count);verify_graph(plan,ops,ends)
            score=(sum(x[0]!='c' for x in ops),sum(x[0]=='m' for x in ops),len(ops))
            candidates.append((score,family,style,ops,ends))
    if include_baseline:
        old,ends=baseline_graph(plan);score=(sum(x[0]!='c' for x in old),sum(x[0]=='m' for x in old),len(old));candidates.append((score,'baseline','original',old,ends))
    best=min(candidates,key=lambda v:v[:3])
    return {'ops':best[3],'ends':best[4],'selected':best[1:3],'component_counts':tuple(map(len,components)),'component_equivalence':valid,'candidates':tuple({'family':f,'style':s,'arithmetic':k[0],'multiplications':k[1],'nodes':k[2]} for k,f,s,_,_ in candidates)}

def compile_searched_graph(plan):
    # Fixed reproducible winner from the 288-trial structural search. Recheck
    # every call rather than trusting its original candidate receipt.
    if plan.n!=64 or plan.angle_count!=16 or len(plan.observables)!=23:raise ValueError('searched route scope')
    comps=[_components(plan,x,z) for x,z in plan.observables]
    expr=tuple(_expr('m',[_fact_expr(_pkey(v),'gain') for v in group]) for group in comps)
    ops,ends=lower(expr,32,seed=1,policy=0);verify_graph(plan,ops,ends)
    return {'ops':ops,'ends':ends,'selected':('components','gain',1,0)}

def graph_signature(plan,ops,ends):
    data={'angles':plan.angle_count,'outputs':[_pkey(p) for p in polys_from_plan(plan)],'ops':ops,'ends':ends}
    return hashlib.sha256(json.dumps(data,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def c_function(name,plan,ops,ends):
    if not name.isidentifier():raise ValueError('function name')
    verify_graph(plan,ops,ends);na=plan.angle_count;nb=2*na;no=len(ends);N=nb+len(ops)
    lines=[f'const char *{name}_signature(void){{return "{graph_signature(plan,ops,ends)}";}}',f'int {name}(size_t rows,const double *angles,const double *up,double *out,double *da) {{',
     'if(!rows||rows>1024||!angles||!out||(up&&!da)||(!up&&da))return 1;',
     f'for(size_t r=0;r<rows;r++){{const double *a=angles+r*{na}; double *y=out+r*{no};']
    for i in range(na):lines.extend([f'if(!isfinite(a[{i}]))return 2;',f'double v{2*i}=sin(a[{i}]),v{2*i+1}=cos(a[{i}]);'])
    for j,(op,a,b) in enumerate(ops,nb):
        e=f'{a}.0' if op=='c' else f'v{a}{"*" if op=="m" else "+"}v{b}'
        lines.append(f'double v{j}={e};')
    for j,i in enumerate(ends):lines.append(f'y[{j}]=v{i};')
    lines.append(f'if(up){{const double *u=up+r*{no};double *g=da+r*{na};')
    # One direct adjoint expression per live node; no indirect visits/memset.
    adj=defaultdict(list)
    for j,i in enumerate(ends):adj[i].append(f'u[{j}]')
    for j in range(N-1,-1,-1):
        if not adj[j]:continue
        lines.append(f'double d{j}='+ '+'.join(adj[j])+';')
        if j<nb:continue
        op,a,b=ops[j-nb]
        if op=='m':adj[a].append(f'd{j}*v{b}');adj[b].append(f'd{j}*v{a}')
        elif op=='a':adj[a].append(f'd{j}');adj[b].append(f'd{j}')
    for j in range(na):
        a,b=2*j,2*j+1;left=f'd{a}*v{b}' if adj[a] else '0.0';right=f'd{b}*v{a}' if adj[b] else '0.0'
        lines.append(f'g[{j}]={left}-{right};')
    lines.extend(['}','}','return 0;}'])
    return '\n'.join(lines)+'\n'

class NativeFactoredPhase:
    def __init__(self,plan,library,name,*,baseline=False,searched=False):
        self.plan=plan;self.angle_count=plan.angle_count;self.nout=len(plan.observables)
        if baseline and searched:raise ValueError('ambiguous graph route')
        self.graph=compile_searched_graph(plan) if searched else compile_factor_graph(plan,include_baseline=not hasattr(plan,'polynomials')) if not baseline else dict(zip(('ops','ends'),baseline_graph(plan)))
        self.lib=C.CDLL(str(Path(library).resolve()));sig=getattr(self.lib,name+'_signature');sig.argtypes=[];sig.restype=C.c_char_p
        if sig().decode()!=graph_signature(plan,self.graph['ops'],self.graph['ends']):raise ValueError('native graph signature mismatch')
        self.fn=getattr(self.lib,name)
        self.fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p];self.fn.restype=C.c_int
    def evaluate(self,a,upstream=None):
        a=np.ascontiguousarray(a,dtype=float)
        if a.ndim!=2 or a.shape[1]!=self.angle_count or not 1<=len(a)<=1024 or not np.isfinite(a).all():raise ValueError('angle domain')
        if upstream is not None:
            upstream=np.ascontiguousarray(upstream,dtype=float)
            if upstream.shape!=(len(a),self.nout) or not np.isfinite(upstream).all():raise ValueError('upstream domain')
        out=np.empty((len(a),self.nout));da=None if upstream is None else np.empty_like(a)
        ptr=lambda v:None if v is None else v.ctypes.data
        if self.fn(len(a),ptr(a),ptr(upstream),ptr(out),ptr(da)):raise RuntimeError('native factored phase rejected')
        return out if upstream is None else (out,da)

def c_vector_function(name,scalar,plan,ops,ends,lanes):
    """Emit the same proved DAG across independent rows, SIMD libmvec trig.

    Hardware dispatch happens in the scalar wrapper. The remainder and any
    unavailable ISA use the scalar implementation; no fast-math reassociation.
    """
    if lanes not in (4,8) or not name.isidentifier() or not scalar.isidentifier():raise ValueError('SIMD route')
    verify_graph(plan,ops,ends);na=plan.angle_count;nb=2*na;no=len(ends);N=nb+len(ops);typ=f'axiom_v{lanes}';isa='avx2' if lanes==4 else 'avx512f';prefix='_ZGVdN4v_' if lanes==4 else '_ZGVeN8v_'
    vec=lambda seq:'('+typ+'){'+','.join(seq)+'}'
    splat=lambda x:vec([x]*lanes)
    gather=lambda ptr,stride,j:vec([f'{ptr}[{i*stride+j}]' for i in range(lanes)])
    lines=[f'const char *{name}_signature(void){{return "{graph_signature(plan,ops,ends)}";}}',
           '#if defined(AXIOM_LIBMVEC)',
           f'__attribute__((target("{isa}"))) static int {name}_impl(size_t rows,const double *angles,const double *up,double *out,double *da){{',
           f'for(size_t r=0;r+{lanes}<=rows;r+={lanes}){{const double *a=angles+r*{na}; double *y=out+r*{no};']
    for i in range(na):
        lines.append(f'{typ} a{i}={gather("a",na,i)};')
        lines.append(f'{typ} v{2*i}={prefix}sin(a{i}), v{2*i+1}={prefix}cos(a{i});')
    for j,(op,a,b) in enumerate(ops,nb):
        e=splat(f'{a}.0') if op=='c' else f'v{a}{"*" if op=="m" else "+"}v{b}'
        lines.append(f'{typ} v{j}={e};')
    for j,i in enumerate(ends):
        for lane in range(lanes):lines.append(f'y[{lane*no+j}]=v{i}[{lane}];')
    lines.append(f'if(up){{const double *u=up+r*{no};double *g=da+r*{na};')
    adj=defaultdict(list)
    for j,i in enumerate(ends):
        lines.append(f'{typ} u{j}={gather("u",no,j)};');adj[i].append(f'u{j}')
    for j in range(N-1,-1,-1):
        if not adj[j]:continue
        lines.append(f'{typ} d{j}='+'+'.join(adj[j])+';')
        if j<nb:continue
        op,a,b=ops[j-nb]
        if op=='m':adj[a].append(f'd{j}*v{b}');adj[b].append(f'd{j}*v{a}')
        elif op=='a':adj[a].append(f'd{j}');adj[b].append(f'd{j}')
    for j in range(na):
        a,b=2*j,2*j+1;left=f'd{a}*v{b}' if adj[a] else splat('0.0');right=f'd{b}*v{a}' if adj[b] else splat('0.0')
        lines.append(f'{typ} g{j}={left}-{right};')
        for i in range(lanes):lines.append(f'g[{i*na+j}]=g{j}[{i}];')
    lines.extend(['}','}',f'size_t r=rows-rows%{lanes};return r==rows?0:{scalar}(rows-r,angles+r*{na},up?up+r*{no}:0,out+r*{no},da?da+r*{na}:0);}}','#endif',
                  f'int {name}(size_t rows,const double *angles,const double *up,double *out,double *da){{',
                  'if(!rows||rows>1024||!angles||!out||(up&&!da)||(!up&&da))return 1;',
                  f'for(size_t i=0;i<rows*{na};i++)if(!isfinite(angles[i]))return 2;',
                  '#if defined(AXIOM_LIBMVEC)',f'if(__builtin_cpu_supports("{isa}"))return {name}_impl(rows,angles,up,out,da);','#endif',f'return {scalar}(rows,angles,up,out,da);}}'])
    return '\n'.join(lines)+'\n'

class FactoredPhaseGraph:
    """Portable general exact graph executor; native generation is optional."""
    def __init__(self,plan):
        self.plan=plan;self.graph=compile_factor_graph(plan,include_baseline=not hasattr(plan,'polynomials'))
        self.angle_count=plan.angle_count;self.nout=len(plan.observables)
    def evaluate(self,a,upstream=None):
        a=np.asarray(a,float);nbase=2*self.angle_count
        if a.ndim!=2 or a.shape[1]!=self.angle_count or not 1<=len(a)<=1024 or not np.isfinite(a).all():raise ValueError('angle domain')
        if upstream is not None:
            upstream=np.asarray(upstream,float)
            if upstream.shape!=(len(a),self.nout) or not np.isfinite(upstream).all():raise ValueError('upstream domain')
        ops,ends=self.graph['ops'],self.graph['ends']
        values=np.empty((nbase+len(ops),len(a)));values[:nbase]=np.stack((np.sin(a),np.cos(a)),axis=2).reshape(len(a),nbase).T
        for i,(op,k,l) in enumerate(ops,nbase):
            values[i]=k if op=='c' else values[k]*values[l] if op=='m' else values[k]+values[l]
        out=values[list(ends)].T
        if upstream is None:return out
        adj=np.zeros_like(values)
        for i,end in enumerate(ends):adj[end]+=upstream[:,i]
        for j in range(len(ops)-1,-1,-1):
            op,k,l=ops[j];d=adj[nbase+j]
            if op=='m':adj[k]+=d*values[l];adj[l]+=d*values[k]
            elif op=='a':adj[k]+=d;adj[l]+=d
        return out,adj[:nbase:2].T*values[1:nbase:2].T-adj[1:nbase:2].T*values[:nbase:2].T
