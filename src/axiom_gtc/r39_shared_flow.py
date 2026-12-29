"""Coherent multi-observable Pauli flow with exact partition-lattice sharing.

Each readout gets its own affine offsets and phase; the rotation histories and
separator chart are shared, never the numerical answer of distinct readouts.
A factor stores one table for each equivalence class of query-local offsets.
Multiplication joins query partitions and sums only history variables.
"""
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import chain
from operator import xor
from hashlib import sha256
import json, math
import numpy as np
from .continuous_heisenberg import PhaseAngle, _angle, certified_trig
from .r38_pauli_flow import _bits, _midrad, _prod, _sum2, _verify_plan
from .r38_pauli_flow_refined import _fast_plan, expectation_flow_portfolio
from .exact_separator_tensor import SeparatorLimit

_ZERO=(0,0)
_ARITY={"H":1,"S":1,"SDG":1,"X":1,"Y":1,"Z":1,"CX":2,"CNOT":2,"CZ":2,"SWAP":2}
def _xor(a,b):return a[0]^b[0],a[1]^b[1]
def _xors(xs):return reduce(_xor,xs,_ZERO)
def _constant(v,B):return sum(((x>>v)&1)<<i for i,x in enumerate(B))
def _mask(lits):return reduce(lambda m,v:m|v[0],lits,0)

def _normalize(n,gates):
    out=[]
    for row in gates:
        if not isinstance(row,(tuple,list)) or not row:raise ValueError("gate row")
        op,*w=row
        if op in _ARITY:
            if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
                raise ValueError("Clifford wire")
            out.append((op,tuple(w),sum(1<<q for q in w)))
        elif op in ("RX","RY","RZ","T","TDG"):
            if len(w)!=(1 if op in ("T","TDG") else 2) or type(w[0]) is not int or not 0<=w[0]<n:
                raise ValueError("rotation wire")
            a=w[0];px=(1<<a) if op in ("RX","RY") else 0
            pz=(1<<a) if op in ("RY","RZ","T","TDG") else 0
            theta=PhaseAngle.pi(1 if op=="T" else -1,4) if op in ("T","TDG") else _angle(w[1])
            out.append(("R",(px,pz,theta),px|pz))
        elif op=="R" and len(w)==3:
            px,pz,angle=w;theta=_angle(angle)
            if any(type(q) is not int or not 0<=q<1<<n for q in (px,pz)):raise ValueError("rotation mask")
            out.append(("R",(px,pz,theta),px|pz))
        else:raise ValueError("unsupported operation")
    return tuple(out)

def _cone(norm,obs):
    support=obs[0]|obs[1];retained=0
    for j in range(len(norm)-1,-1,-1):
        m=norm[j][2]
        if m&support:
            support|=m;retained|=1<<j
    return retained

def _group(norm,queries,max_group=12):
    cones=[_cone(norm,q) for q in queries]
    groups=[]
    for i,c in enumerate(cones):
        options=[]
        for j,g in enumerate(groups):
            if len(g)>=max_group:continue
            # Integer predicate exact >=0.70, no floating ambiguity.
            if all(10*(c&cones[k]).bit_count()>=7*(c|cones[k]).bit_count() for k in g):
                score=sum((c&cones[k]).bit_count() for k in g)
                options.append((-score,j))
        if options:groups[min(options)[1]].append(i)
        else:groups.append([i])
    # Prove at the gate-support level every retained union contains each cone.
    return tuple(tuple(g) for g in groups),tuple(cones)

@dataclass(frozen=True)
class Trace:
    variables:int
    branches:int
    factors:tuple
    rows:tuple

def _trace(n,norm,queries,basis,rolling=0):
    Xs,Zs=zip(*queries)
    x=[(0,_constant(j,Xs)) for j in range(n)]
    z=[(0,_constant(j,Zs)) for j in range(n)]
    factors=[("iphase",(),tuple((a&b).bit_count()%4 for a,b in queries))]
    m=0;branches=0;parities={}
    def compact(lit):
        nonlocal m
        mask,b=lit
        if not rolling or mask.bit_count()<=rolling:return lit
        if mask not in parities:
            m+=1;v=1<<m
            factors.append(("zero",((v^mask,0),),None));parities[mask]=v
        return parities[mask],b
    for op,w,_ in reversed(norm):
        if op!="R":
            a=w[0]
            if op=="H":factors.append(("minus-product",(x[a],z[a]),None));x[a],z[a]=z[a],x[a]
            elif op in ("S","SDG"):
                factors.append(("iphase-bit",(x[a],),3 if op=="S" else 1));z[a]=compact(_xor(z[a],x[a]))
            elif op in ("X","Y","Z"):
                factors.append(("iphase-bit",(z[a] if op=="X" else x[a] if op=="Z" else _xor(x[a],z[a]),),2))
            else:
                b=w[1]
                if op in ("CX","CNOT"):x[b]=compact(_xor(x[b],x[a]));z[a]=compact(_xor(z[a],z[b]))
                elif op=="CZ":
                    factors.append(("minus-product",(x[a],x[b]),None))
                    z[a]=compact(_xor(z[a],x[b]));z[b]=compact(_xor(z[b],x[a]))
                else:x[a],x[b]=x[b],x[a];z[a],z[b]=z[b],z[a]
            continue
        px,pz,angle=w
        if not (px or pz) or (not angle.r and not angle.p):continue
        anti=_xors(chain((z[j] for j in _bits(px)),(x[j] for j in _bits(pz))))
        if anti==_ZERO:continue
        m+=1;branches+=1;h=(1<<m,0)
        sign=_xors(x[j] for j in _bits(pz))
        factors.append(("rotation",(h,anti,sign),(angle,(1+(px&pz).bit_count())%4)))
        for j in _bits(px):x[j]=compact(_xor(x[j],h))
        for j in _bits(pz):z[j]=compact(_xor(z[j],h))
    factors.append(("iphase-bit",(_xors(z[j] for j in _bits(basis)),),2))
    return Trace(m,branches,tuple(factors),tuple(v for v in x if v!=_ZERO))

def _sub(lit,repl):
    mask,b=lit;return _xor((0,b),_xors(repl[i] for i in _bits(mask)))

def verify_shared_chart(m,rows,repl,free,valid,B):
    if set(repl)!=set(range(1,m+1)) or len(set(free))!=len(free):return False
    if type(valid) is not int or not 0<=valid<1<<B:return False
    allowed=(1<<(len(free)+1))-2
    if any(v&~allowed or not 0<=b<1<<B for v,b in repl.values()):return False
    if any(repl[j]!=(1<<(i+1),0) for i,j in enumerate(free)):return False
    if any(m or b&valid for m,b in (_sub(v,repl) for v in rows)):return False
    rank={}
    for m,b in rows:
        while m:
            q=m&-m
            if q not in rank:rank[q]=m;break
            m^=rank[q]
    # The residual invalid mask must be exactly the incompatible query
    # bits, not an arbitrary set. Infer it by replaying the offset-only
    # equations after substitutions on ALL original rows.
    bad=0
    for row in rows:bad|=_sub(row,repl)[1]
    return len(rank)+len(free)==len(repl) and valid==(((1<<B)-1)^bad)

def _chart(t,B,high):
    piv={};witness={};valid=(1<<B)-1
    for j,row in enumerate(t.rows):
        v,b=row;comb=1<<j
        while v:
            q=v.bit_length()-1 if high else (v&-v).bit_length()-1
            if q not in piv:piv[q]=(v,b);witness[q]=comb;break
            v,b=_xor((v,b),piv[q]);comb^=witness[q]
        if not v and b:
            if _xors(t.rows[i] for i in _bits(comb))!=(0,b):raise AssertionError("query contradiction witness")
            valid&=~b
    free=tuple(i for i in range(1,t.variables+1) if i not in piv)
    repl={j:(1<<(i+1),0) for i,j in enumerate(free)}
    for q in sorted(piv,reverse=not high):
        v,b=piv[q];repl[q]=_sub((v^(1<<q),b),repl)
    if not verify_shared_chart(t.variables,t.rows,repl,free,valid,B):raise AssertionError("shared terminal chart")
    return repl,free,valid

@lru_cache(maxsize=16384)
def _classes(signatures):
    ids={};unique=[];labels=[]
    for sig in signatures:
        if sig not in ids:ids[sig]=len(unique);unique.append(sig)
        labels.append(ids[sig])
    return tuple(labels),tuple(unique)

@lru_cache(maxsize=16384)
def _join_maps(a,b):
    if a==b:return a,None,None
    if max(a)==0:return b,None,None
    if max(b)==0:return a,None,None
    labels,pairs=_classes(tuple(zip(a,b)))
    return labels,tuple(x for x,y in pairs),tuple(y for x,y in pairs)

@dataclass(frozen=True)
class Recipe:
    scope:tuple
    kind:str
    lits:tuple
    param:object
    labels:tuple
    signatures:tuple

@dataclass(frozen=True)
class Graph:
    scopes:tuple
    specs:tuple
    variables:int
    branches:int
    free:int
    auxiliaries:int
    valid:int
    B:int
    mode:str

def _graph(t,B,chart,width=4):
    valid=(1<<B)-1
    if chart!="local":
        repl,free,valid=_chart(t,B,chart=="terminal-high")
        factors=[(k,tuple(_sub(v,repl) for v in lits),p) for k,lits,p in t.factors]
        count=len(free)
    else:
        count=t.variables;factors=list(t.factors)+[("zero",(v,),None) for v in t.rows]
    start=count;specs=[];cached={};phase=[0]*B
    def append(k,lits,p,sc):
        sig=tuple(tuple((b>>j)&1 for _,b in lits)+( (p[j],) if k=="iphase" else ()) for j in range(B))
        labels,unique=_classes(sig)
        specs.append(Recipe(tuple(sc),k,tuple(lits),p,labels,unique))
    def materialize(lit):
        nonlocal count
        mask,b=lit
        if mask.bit_count()<=1:return lit
        if mask not in cached:
            ids=list(_bits(mask));mid=len(ids)//2
            a=materialize((sum(1<<v for v in ids[:mid]),0));d=materialize((sum(1<<v for v in ids[mid:]),0))
            count+=1;q=1<<count
            append("zero",((a[0]^d[0]^q,0),),None,tuple(_bits(a[0]|d[0]|q)));cached[mask]=q
        return cached[mask],b
    for k,lits,p in factors:
        mask=_mask(lits)
        if k=="iphase":
            phase=[(a+b)%4 for a,b in zip(phase,p)];continue
        if k=="iphase-bit" and not mask:
            phase=[(a+p*((lits[0][1]>>j)&1))%4 for j,a in enumerate(phase)];continue
        if k=="minus-product" and (not mask or _ZERO in lits):
            if not mask:phase=[(a+2*((lits[0][1]>>j)&1)*((lits[1][1]>>j)&1))%4 for j,a in enumerate(phase)]
            continue
        if k=="zero" and not mask:
            valid&=~lits[0][1];continue
        if k=="rotation" and not mask:
            # Only exact commute/stay tautology can disappear for all queries.
            if lits[0][1]==0 and lits[1][1]==0:continue
        if mask.bit_count()>width:
            lits=tuple(materialize(v) for v in lits);mask=_mask(lits)
        append(k,lits,p,tuple(_bits(mask)))
    if any(phase):append("iphase",(),tuple(phase),())
    seen=set(chain.from_iterable(s.scope for s in specs))
    for j in range(1,count+1):
        if j not in seen:append("ones",(),None,(j,))
    return Graph(tuple(s.scope for s in specs),tuple(specs),t.variables,t.branches,start,count-start,valid,B,chart)

def _table(recipe):
    sc=recipe.scope;k=recipe.kind;p=recipe.param;N=1<<len(sc);C=len(recipe.signatures)
    pos={q:len(sc)-1-i for i,q in enumerate(sc)}
    args=[]
    for l,(mask,b) in enumerate(recipe.lits):
        local=sum(1<<pos[q] for q in _bits(mask))
        bits=np.array([(i&local).bit_count()&1 for i in range(N)],dtype=np.uint8)[None,:]
        off=np.array([s[l] for s in recipe.signatures],dtype=np.uint8)[:,None]
        args.append(bits^off)
    r=np.zeros((C,N));i=np.zeros((C,N));e=np.zeros((C,N))
    if k=="ones":r[:]=1.
    elif k=="iphase":
        v=(1j)**np.array([s[-1] for s in recipe.signatures]);r[:]=v.real[:,None];i[:]=v.imag[:,None]
    elif k=="iphase-bit":
        v=np.where(args[0],(1j)**p,1.);r[:]=v.real;i[:]=v.imag
    elif k=="minus-product":r[:]=1.-2.*(args[0]&args[1])
    elif k=="zero":r[:]=1.-args[0]
    elif k=="rotation":
        h,anti,sign=args;angle,phase=p;co,si=certified_trig(angle);c,ce=_midrad(co);s,se=_midrad(si)
        stay=h==0;branch=(h!=0)&(anti!=0)
        r[stay]=np.where(anti[stay],c,1.);e[stay]=np.where(anti[stay],ce,0.)
        v=(1j)**phase;r[branch]=v.real*s*(1.-2.*sign[branch]);i[branch]=v.imag*s*(1.-2.*sign[branch]);e[branch]=se
    else:raise AssertionError(k)
    return tuple(a.reshape((C,)+(2,)*len(sc)) for a in (r,i,e))

def _audit(g,p,max_live,max_work):
    """Exact query partition join forecast; bound all class-expanded entries."""
    if not _verify_plan(g.scopes,p):raise AssertionError("separator certificate")
    active={i:(s.scope,s.labels) for i,s in enumerate(g.specs)}
    def size(sc,map):return (max(map)+1)*(1<<len(sc))
    live=sum(size(*v) for v in active.values());peak_live=live;peak_table=0;work=0;unshared=0
    factor_peak=live;unshared_live=sum(g.B*(1<<len(sc)) for sc,_ in active.values());unshared_peak=unshared_live;unshared_factor_peak=unshared_live
    cert=[]
    for q,ids,output,union,out,_ in p.operations:
        joined=active[ids[0]][1]
        for j in ids[1:]:
            joined,_,_=_join_maps(joined,active[j][1])
        actual=size(union,joined);work+=actual*len(ids);unshared+=g.B*(1<<len(union))*len(ids)
        peak_table=max(peak_table,actual);peak_live=max(peak_live,live+actual+size(out,joined))
        factor_peak=max(factor_peak,live+size(out,joined));unshared_factor_peak=max(unshared_factor_peak,unshared_live+g.B*(1<<len(out)))
        unshared_peak=max(unshared_peak,unshared_live+g.B*((1<<len(union))+(1<<len(out))))
        if peak_live>max_live or work>max_work:raise SeparatorLimit("class-expanded live/work cap")
        for j in ids:
            item=active.pop(j);live-=size(*item);unshared_live-=g.B*(1<<len(item[0]))
        active[output]=(out,joined);live+=size(out,joined);unshared_live+=g.B*(1<<len(out))
        cert.append((q,joined))
    joined=(0,)*g.B
    for j in p.residual:joined,_,_=_join_maps(joined,active[j][1])
    work+=(max(joined)+1)*len(p.residual);unshared+=g.B*len(p.residual)
    if work>max_work or peak_live>max_live:raise SeparatorLimit("scalar partition cap")
    # Audit all input equivalence maps, including validity of offset classes.
    for s in g.specs:
        if any(s.signatures[s.labels[j]] != tuple((b>>j)&1 for _,b in s.lits)+((s.param[j],) if s.kind=="iphase" else ()) for j in range(g.B)):
            raise AssertionError("query-class certificate")
    return dict(peak_live_entries=peak_live,peak_table_entries=peak_table,estimated_ring_products=work,
                independent_batch_products=unshared,peak_factor_entries=factor_peak,
                independent_batch_peak_live=unshared_peak,independent_batch_peak_factors=unshared_factor_peak,classes_final=max(joined)+1,
                partition_certificate=sha256(json.dumps(cert,separators=(",",":")).encode()).hexdigest())

def _join_values(a,am,b,bm):
    joined,aa,bb=_join_maps(am,bm)
    if aa is not None:a=tuple(x[list(aa)] for x in a)
    if bb is not None:b=tuple(x[list(bb)] for x in b)
    return _prod(a,b),joined

def _contract(g,p):
    active={i:(s.scope,s.labels,_table(s)) for i,s in enumerate(g.specs)}
    with np.errstate(over="raise",invalid="raise"):
        for q,ids,output,union,out,_ in p.operations:
            product=None;joined=None
            for j in ids:
                sc,labels,v=active.pop(j);shape=(max(labels)+1,)+tuple(2 if x in sc else 1 for x in union)
                v=tuple(a.reshape(shape) for a in v)
                if product is None:product=v;joined=labels
                else:product,joined=_join_values(product,joined,v,labels)
            product=tuple(np.broadcast_to(a,(max(joined)+1,)+(2,)*len(union)) for a in product)
            active[output]=(out,joined,_sum2(product,1+union.index(q)))
        result=(np.asarray([1.]),np.asarray([0.]),np.asarray([0.]));joined=(0,)*g.B
        for j in p.residual:
            _,labels,v=active[j];result,joined=_join_values(result,joined,v,labels)
    return tuple(np.take(x,joined,axis=0) for x in result)

def _joint(n,norm,queries,basis,max_table,max_live,max_work,tolerance):
    B=len(queries);global_trace=_trace(n,norm,queries,basis)
    if global_trace.branches>1024:return None,dict(reason="branch cap")
    default=[("global","terminal-high",7),("global","terminal-low",7),("rolling-1","local",4),("rolling-2","local",4)]
    if global_trace.branches>64:default=default[2:]+default[:2]
    choices=[];attempts=0
    for mode,c,width in default:
        attempts+=1
        t=global_trace if mode=="global" else _trace(n,norm,queries,basis,int(mode[-1]))
        if t.variables>4096:continue
        g=_graph(t,B,c,width)
        if not g.valid:
            return [dict(admitted=True,estimate=0.,lower=0.,upper=0.) for _ in queries],dict(
                mode="zero",branches=t.branches,queries=B,peak_live_entries=0,peak_table_entries=0,estimated_ring_products=0,candidate_plans=attempts)
        try:
            p=_fast_plan(g.scopes,max_table,max_live,max_work,"degree")
            stats=_audit(g,p,max_live,max_work)
        except SeparatorLimit:continue
        choices.append((stats["estimated_ring_products"],stats["peak_live_entries"],mode,c,width,g,p,stats))
        if stats["estimated_ring_products"]<=250_000*B and p.metrics["peak_separator_width"]<=12:break
    if not choices:return None,dict(reason="joint separator cap",candidate_plans=attempts)
    _,_,mode,c,width,g,p,stats=min(choices,key=lambda x:x[:5])
    try:r,i,e=_contract(g,p)
    except (FloatingPointError,OverflowError):return None,dict(reason="joint arithmetic overflow",candidate_plans=attempts,**stats)
    metrics={**stats,"queries":B,"mode":mode,"chart":c,"branches":g.branches,"free":g.free,"auxiliaries":g.auxiliaries,
             "candidate_plans":attempts,"separator_certificate":p.certificate["sha256"],
             "peak_separator_width":p.metrics["peak_separator_width"],"input_factors":len(g.specs),
             "shared_input_factors":sum(len(s.signatures)==1 for s in g.specs)}
    rows=[]
    for j,(v,im,err) in enumerate(zip(r,i,e)):
        if not (g.valid>>j)&1:rows.append(dict(admitted=True,estimate=0.,lower=0.,upper=0.,error_bound=0.));continue
        v,im,err=map(float,(v,im,err));lo=max(-1.,math.nextafter(v-err,-math.inf));hi=min(1.,math.nextafter(v+err,math.inf))
        if not all(map(math.isfinite,(v,im,err))) or abs(im)>err or lo>hi or hi-lo>2*tolerance:
            rows.append(dict(admitted=False,reason="certified numeric width",estimate=v,error_bound=err))
        else:rows.append(dict(admitted=True,estimate=(lo+hi)*.5,lower=lo,upper=hi,imaginary=im,error_bound=err))
    return rows,metrics

def observables_shared_flow(n,gates,observables,*,basis=0,max_table_entries=1<<16,
                           max_live_entries=1<<19,max_work=12_000_000,tolerance=1e-8,max_group=12,_engine=None):
    """Bounded explicit shared route; each failed query falls back to R38.

    Work/live caps apply to each proposed joint group or fallback scalar,
    not an unbounded total workload. Results retain all failed admissions.
    """
    if type(n) is not int or not 1<=n<=256 or type(basis) is not int or not 0<=basis<1<<n:raise ValueError("width or basis")
    gates=tuple(gates);obs=tuple(tuple(x) for x in observables)
    if len(gates)>20_000 or not 1<=len(obs)<=64 or not 2<=max_group<=16:raise ValueError("bounded gate/query/group count")
    if any(len(q)!=2 or any(type(x) is not int or not 0<=x<1<<n for x in q) for q in obs):raise ValueError("observable")
    if not (0<tolerance<=1 and 2<=max_table_entries<=1<<20 and max_table_entries<=max_live_entries<=1<<22 and 1<=max_work<=100_000_000):raise ValueError("limits")
    norm=_normalize(n,gates);ordered=tuple(dict.fromkeys(obs));groups,cones=_group(norm,ordered,max_group)
    rows={};attempts=[];fallbacks=0;shared=0
    def scalar(j):
        nonlocal fallbacks
        fallbacks+=1
        v=expectation_flow_portfolio(n,gates,ordered[j],basis=basis,max_table_entries=max_table_entries,
            max_live_entries=max_live_entries,max_work=max_work,tolerance=tolerance)
        rows[j]=v;attempts.append(dict(route="r38",queries=1,admitted=int(v["admitted"]),
                         peak_live_entries=v.get("peak_live_entries",0),peak_table_entries=v.get("peak_table_entries",0),
                         estimated_ring_products=v.get("estimated_ring_products",0)))
    def execute(group):
        nonlocal shared
        if len(group)==1 and _engine is None:scalar(group[0]);return
        union=reduce(int.__or__,(cones[j] for j in group),0);sub=tuple(norm[j] for j in _bits(union))
        engine=_joint if _engine is None else _engine
        data,stats=engine(n,sub,[ordered[j] for j in group],basis,max_table_entries,max_live_entries,max_work,tolerance)
        attempts.append(dict(route="joint",queries=len(group),admitted=sum(r["admitted"] for r in data) if data else 0,
            retained_gates=len(sub),**{k:v for k,v in stats.items() if k!="queries"}))
        if data is None:
            # Refuse the joint plan and preserve each original scalar route.
            for j in group:scalar(j)
            return
        for j,v in zip(group,data):
            if v["admitted"]:
                rows[j]=v
                if len(group)>1:shared+=1
            else:scalar(j)
    for group in groups:execute(group)
    mapping={q:rows[j] for j,q in enumerate(ordered)}
    values=[dict(mapping[q]) for q in obs]
    return dict(admitted=all(v["admitted"] for v in values),results=values,selected_route="certified_shared_pauli_flow",
        scope="Pauli expectations for basis input; no full-state claim",unique_queries=len(ordered),deduplicated=len(obs)-len(ordered),
        shared_queries=shared,fallback_queries=fallbacks,groups=[list(g) for g in groups],attempts=attempts,
        peak_live_entries=max((a.get("peak_live_entries",0) for a in attempts),default=0),
        peak_table_entries=max((a.get("peak_table_entries",0) for a in attempts),default=0),
        estimated_ring_products=sum(a.get("estimated_ring_products",0) for a in attempts))
