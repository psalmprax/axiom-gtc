"""R38-B lazy structural charts and rolling affine parity separators."""
import math,json
from dataclasses import dataclass
from hashlib import sha256
from collections import defaultdict
from functools import reduce
from itertools import chain
import numpy as np
from .r38_pauli_flow import (_bits,_xor,_chart,_substitute,_trace,_contract,_midrad,Graph,_ARITY)
from .continuous_heisenberg import PhaseAngle,certified_trig,_angle
from .exact_separator_tensor import _Plan,SeparatorLimit

def _trace_rolling(n,gates,observable,basis,limit=1):
    # Bit 0 is an affine constant, bits 1..m are history choices.
    x,z=([int(a>>j&1) for j in range(n)] for a in observable)
    factors=[("iphase",(),(observable[0]&observable[1]).bit_count()%4)]
    m=0;branches=0;parities={}
    def compact(lit):
        nonlocal m
        mask=lit&~1;b=lit&1
        if mask.bit_count()<=limit:return lit
        if mask not in parities:
            m+=1;v=1<<m
            factors.append(("zero",(v^mask,),None));parities[mask]=v
        return parities[mask]^b
    for g in reversed(gates):
        if not isinstance(g,(tuple,list)) or not g:raise ValueError("gate row")
        op,*w=g
        if op in _ARITY:
            if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
                raise ValueError("Clifford wire")
            a=w[0]
            if op=="H":
                factors.append(("minus-product",(x[a],z[a]),None));x[a],z[a]=z[a],x[a]
            elif op in ("S","SDG"):
                # S† X S = -i XZ; SDG† X SDG = i XZ.
                factors.append(("iphase-bit",(x[a],),3 if op=="S" else 1));z[a]=compact(z[a]^x[a])
            elif op in ("X","Y","Z"):
                factors.append(("iphase-bit",((z[a] if op=="X" else x[a] if op=="Z" else x[a]^z[a]),),2))
            else:
                b=w[1]
                if op in ("CX","CNOT"):x[b]=compact(x[b]^x[a]);z[a]=compact(z[a]^z[b])
                elif op=="CZ":
                    factors.append(("minus-product",(x[a],x[b]),None));z[a]=compact(z[a]^x[b]);z[b]=compact(z[b]^x[a])
                else:x[a],x[b]=x[b],x[a];z[a],z[b]=z[b],z[a]
            continue
        if op in ("RX","RY","RZ","T","TDG"):
            if len(w)!=(1 if op in ("T","TDG") else 2) or type(w[0]) is not int or not 0<=w[0]<n:
                raise ValueError("rotation wire")
            a=w[0]
            px=(1<<a) if op in ("RX","RY") else 0
            pz=(1<<a) if op in ("RY","RZ","T","TDG") else 0
            angle=PhaseAngle.pi(1 if op=="T" else -1,4) if op in ("T","TDG") else _angle(w[1])
        elif op=="R" and len(w)==3:
            px,pz,angle=w;angle=_angle(angle)
            if any(type(q) is not int or not 0<=q<1<<n for q in (px,pz)):raise ValueError("rotation mask")
        else:raise ValueError("unsupported operation")
        if not (px or pz) or (not angle.r and not angle.p):continue
        anti=_xor(chain((z[j] for j in _bits(px)),(x[j] for j in _bits(pz))))
        if anti==0:continue
        m+=1;branches+=1;h=1<<m
        # U† Q U = Q if commute, else cos θ Q + i sin θ P Q.
        # P Q incurs the exact sign (-1)^(p_z dot current_x).
        sign=_xor(x[j] for j in _bits(pz))
        factors.append(("rotation",(h,anti,sign),(angle,(1+(px&pz).bit_count())%4)))
        for j in _bits(px):x[j]=compact(x[j]^h)
        for j in _bits(pz):z[j]=compact(z[j]^h)
    rows=tuple(v for v in x if v)
    factors.append(("iphase-bit",(_xor(z[j] for j in _bits(basis)),),2))
    return m,tuple(factors),rows,branches

@dataclass(frozen=True)
class RecipeGraph:
    scopes:tuple
    recipes:tuple
    variables:int
    free:int
    aux:int
    chart:str

def _recipes(m,trace,rows,chart,max_width):
    if chart!="local":
        sol=_chart(m,rows,high=chart=="terminal-high")
        if sol is None:return None
        repl,free=sol
        specs=[(k,tuple(_substitute(l,repl) for l in lits),p) for k,lits,p in trace]
        count=len(free)
    else:
        count=m;specs=list(trace)+[("zero",(v,),None) for v in rows]
    start=count;scopes=[];recipes=[];cached={};phase=0
    def append(k,lits,p,scope):
        scopes.append(tuple(scope));recipes.append((k,lits,p))
    def materialize(lit):
        nonlocal count
        mask=lit&~1;b=lit&1
        if mask.bit_count()<=1:return lit
        if mask not in cached:
            ids=list(_bits(mask));k=len(ids)//2
            a=materialize(_xor(1<<j for j in ids[:k]));d=materialize(_xor(1<<j for j in ids[k:]))
            count+=1;q=1<<count
            append("zero",(a^d^q,),None,tuple(_bits(a|d|q)));cached[mask]=q
        return cached[mask]^b
    for k,lits,p in specs:
        mask=0
        for l in lits:mask|=l&~1
        # Exact constant phases and tautologies do not become graph factors.
        if k=="iphase":phase=(phase+p)%4;continue
        if k=="iphase-bit" and not mask:phase=(phase+p*lits[0])%4;continue
        if k=="minus-product" and (not mask or 0 in lits):
            if lits==(1,1):phase=(phase+2)%4
            continue
        if k=="zero" and not mask:
            if lits[0]:return False
            continue
        if k=="rotation" and not mask:
            # Constant choice and anti bits: preserve a possibly nontrivial trig scalar.
            if lits[0] and not lits[1]:return False
            if not lits[0] and not lits[1]:continue
        if mask.bit_count()>max_width:
            lits=tuple(materialize(l) for l in lits);mask=0
            for l in lits:mask|=l&~1
        append(k,lits,p,tuple(_bits(mask)))
    if phase:append("iphase",(),phase,())
    seen=set(chain.from_iterable(scopes))
    for j in range(1,count+1):
        if j not in seen:append("ones",(),None,(j,))
    return RecipeGraph(tuple(scopes),tuple(recipes),m,start,count-start,chart)

def _tables(g):
    tabs=[]
    for scope,(k,lits,p) in zip(g.scopes,g.recipes):
        N=1<<len(scope);pos={q:len(scope)-1-i for i,q in enumerate(scope)}
        args=[]
        for l in lits:
            mask2=sum(1<<pos[q] for q in _bits(l&~1))
            args.append(np.array([((i&mask2).bit_count()&1)^(l&1) for i in range(N)],dtype=np.uint8))
        r=np.zeros(N);i=np.zeros(N);e=np.zeros(N)
        if k=="ones":r[:]=1.
        elif k=="iphase":v=(1j)**p;r[:]=v.real;i[:]=v.imag
        elif k=="iphase-bit":
            v=np.where(args[0],(1j)**p,1.);r[:]=v.real;i[:]=v.imag
        elif k=="minus-product":r[:]=1.-2.*(args[0]&args[1])
        elif k=="zero":r[:]=1.-args[0]
        elif k=="rotation":
            h,anti,sign=args;angle,phase=p;C,S=certified_trig(angle);c,ce=_midrad(C);s,se=_midrad(S)
            stay=h==0;branch=(h!=0)&(anti!=0)
            r[stay]=np.where(anti[stay],c,1.);e[stay]=np.where(anti[stay],ce,0.)
            v=(1j)**phase;r[branch]=v.real*s*(1.-2.*sign[branch]);i[branch]=v.imag*s*(1.-2.*sign[branch]);e[branch]=se
        else:raise AssertionError(k)
        tabs.append(tuple(a.reshape((2,)*len(scope)) for a in (r,i,e)))
    return Graph(g.scopes,tuple(tabs),g.variables,g.free,g.aux,g.chart)

def _fast_plan(scopes,max_table,max_live,max_work,strategy="degree"):
    active={i:s for i,s in enumerate(scopes)};by=defaultdict(set);adj=defaultdict(int)
    for i,sc in enumerate(scopes):
        mask=_xor(1<<q for q in sc)
        for q in sc:by[q].add(i);adj[q]|=mask^(1<<q)
    buckets=defaultdict(set)
    for q,mask in adj.items():buckets[mask.bit_count()].add(q)
    live=sum(1<<len(s) for s in scopes);peak_live=live
    peak=max((1<<len(s) for s in scopes),default=1);work=0;ops=[];order=[];next_id=len(active)
    if live>max_live:raise SeparatorLimit("initial tensor entries exceed live cap")
    while adj:
        d=min(k for k,v in buckets.items() if v)
        pool=buckets[d] if strategy=="degree" else set().union(*(buckets[k] for k in range(d,d+4)))
        def score(q):
            mask=adj[q];degree=mask.bit_count()
            missing=sum((mask&~adj[v]).bit_count()-1 for v in _bits(mask))//2
            return (missing,degree,q)
        q=min(pool,key=score);ids=tuple(sorted(by[q]));mask=adj[q];union=tuple(_bits(mask|(1<<q)));out=tuple(_bits(mask));entries=1<<len(union)
        work+=entries*len(ids);peak_live=max(peak_live,live+(1<<len(out)));peak=max(peak,entries)
        if entries>max_table or work>max_work or peak_live>max_live:raise SeparatorLimit("separator width, work or live cap")
        pos={v:i for i,v in enumerate(union)};projections=tuple(tuple(pos[v] for v in active[i]) for i in ids)
        ops.append((q,ids,next_id,union,out,projections));order.append(q)
        for j in ids:
            sc=active.pop(j);live-=1<<len(sc)
            for v in sc:by[v].remove(j)
        buckets[mask.bit_count()].remove(q)
        for v in out:
            old=adj[v];buckets[old.bit_count()].remove(v)
            new=(old&~(1<<q))|(mask&~(1<<v));adj[v]=new
            buckets[new.bit_count()].add(v);by[v].add(next_id)
        del adj[q];del by[q]
        active[next_id]=out;live+=1<<len(out);next_id+=1
    if any(active.values()):raise AssertionError("uncontracted separator")
    work+=len(active)
    if work>max_work:raise SeparatorLimit("residual work cap")
    cert={"input_scopes":[list(s) for s in scopes],"elimination_order":order,"separators":[list(op[3]) for op in ops]}
    cert["sha256"]=sha256(json.dumps(cert,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    metrics={"variables":len(order),"elimination_steps":len(ops),"peak_table_entries":peak,"peak_separator_width":(peak-1).bit_length(),
        "peak_live_entries":peak_live,"estimated_ring_products":work,"input_factors":len(scopes),"elimination":strategy}
    return _Plan(tuple(ops),tuple(active),metrics,cert)

def expectation_flow_refined(n,gates,observable,*,basis=0,max_table_entries=1<<16,
                             max_live_entries=1<<19,max_work=12_000_000,tolerance=1e-8):
    """Lazy chart planning. Fixed cheap admission threshold, rolling fallback."""
    if type(n) is not int or not 1<=n<=256 or type(basis) is not int or not 0<=basis<1<<n:
        raise ValueError("width or basis")
    if len(observable)!=2 or any(type(x) is not int or not 0<=x<1<<n for x in observable):raise ValueError("observable")
    if not (0<tolerance<=1 and 2<=max_table_entries<=1<<20 and max_table_entries<=max_live_entries<=1<<22 and 1<=max_work<=100_000_000):
        raise ValueError("resource limits")
    gates=tuple(gates)
    if len(gates)>20_000:raise ValueError("gate cap")
    m,trace,rows=_trace(n,gates,observable,basis)
    if m>1024:return dict(admitted=False,reason="history cap",branches=m)
    candidates=[];fail=[];considered=0
    def candidate(t,c,width,mode,branches):
        nonlocal considered
        count,sp,rs=t;considered+=1
        g=_recipes(count,sp,rs,c,width)
        if g is None or g is False:return "zero"
        for strategy in ("degree","fill"):
            try:
                p=_fast_plan(g.scopes,max_table_entries,max_live_entries,max_work,strategy)
                candidates.append((p.metrics["estimated_ring_products"],p.metrics["peak_live_entries"],mode,c,width,g,p,branches))
                if p.metrics["peak_separator_width"]<=12:break
            except SeparatorLimit as exc:fail.append(str(exc))
        return "ok"
    def zero():
        return dict(admitted=True,estimate=0.,lower=0.,upper=0.,branches=m,free=0,auxiliaries=0,
            chart="inconsistent terminal or zero factor",peak_live_entries=0,peak_table_entries=0,estimated_ring_products=0,candidate_plans=considered)
    cheap=False
    for chart,width in (("terminal-high",7),("terminal-high",4),("terminal-low",7),("terminal-low",4),("local",7),("local",4)):
        if candidate((m,trace,rows),chart,width,"global",m)=="zero":return zero()
        if candidates and candidates[-1][0]<=min(100_000,max_work) and candidates[-1][6].metrics["peak_separator_width"]<=12:
            cheap=True;break
    if not cheap:
        for limit in (1,2):
            mr,tr,rr,br=_trace_rolling(n,gates,observable,basis,limit)
            if mr>4096:continue
            if candidate((mr,tr,rr),"local",4,"rolling-"+str(limit),br)=="zero":return zero()
            if candidates and candidates[-1][0]<=min(100_000,max_work):break
    if not candidates:return dict(admitted=False,reason="separator cap",branches=m,detail=sorted(set(fail)),candidate_plans=considered)
    _,_,mode,chart,width,g,p,branches=min(candidates,key=lambda x:x[:5])
    metrics={**p.metrics,"branches":branches,"free":g.free,"auxiliaries":g.aux,"chart":chart,"local_width":width,
        "mode":mode,"candidate_plans":considered,"certificate":p.certificate["sha256"]}
    try:r,i,e=_contract(_tables(g),p)
    except (FloatingPointError,OverflowError):return dict(admitted=False,reason="arithmetic overflow",**metrics)
    lo=max(-1.,math.nextafter(r-e,-math.inf));hi=min(1.,math.nextafter(r+e,math.inf))
    if not all(map(math.isfinite,(r,i,e))) or abs(i)>e or lo>hi or hi-lo>2*tolerance:
        return dict(admitted=False,reason="certified numeric width",estimate=r,imaginary=i,error_bound=e,**metrics)
    return dict(admitted=True,estimate=(lo+hi)*.5,lower=lo,upper=hi,imaginary=i,error_bound=e,**metrics)

def expectation_flow_portfolio(n,gates,observable,*,basis=0,max_table_entries=1<<16,
                               max_live_entries=1<<19,max_work=12_000_000,tolerance=1e-8):
    """Locality-priority R38-C: bound portfolio overhead without fitted values."""
    if type(n) is not int or not 1<=n<=256 or type(basis) is not int or not 0<=basis<1<<n:
        raise ValueError("width or basis")
    if len(observable)!=2 or any(type(x) is not int or not 0<=x<1<<n for x in observable):raise ValueError("observable")
    if not (0<tolerance<=1 and 2<=max_table_entries<=1<<20 and max_table_entries<=max_live_entries<=1<<22 and 1<=max_work<=100_000_000):
        raise ValueError("resource limits")
    gates=tuple(gates)
    if len(gates)>20_000:raise ValueError("gate cap")
    m,trace,rows=_trace(n,gates,observable,basis)
    if m>1024:return dict(admitted=False,reason="history cap",branches=m)
    default=[("global","terminal-high",7),("global","terminal-low",7),("global","terminal-high",4),
             ("rolling-1","local",4),("rolling-2","local",4),("global","local",4)]
    if m>64:default=default[3:5]+default[:3]+default[5:]
    options=[];attempts=0
    for mode,c,width in default:
        attempts+=1
        if mode=="global":mr,tr,rr,br=m,trace,rows,m
        else:mr,tr,rr,br=_trace_rolling(n,gates,observable,basis,int(mode[-1]))
        if mr>4096:continue
        g=_recipes(mr,tr,rr,c,width)
        if g is None or g is False:
            return dict(admitted=True,estimate=0.,lower=0.,upper=0.,branches=m,free=0,auxiliaries=0,
                chart="inconsistent terminal or zero factor",peak_live_entries=0,peak_table_entries=0,estimated_ring_products=0,candidate_plans=attempts)
        try:p=_fast_plan(g.scopes,max_table_entries,max_live_entries,max_work,"degree")
        except SeparatorLimit:continue
        work=p.metrics["estimated_ring_products"]
        options.append((work,p.metrics["peak_live_entries"],mode,c,width,g,p,br))
        if work<=250_000 and p.metrics["peak_separator_width"]<=12:break
    if not options:return dict(admitted=False,reason="separator cap",branches=m,candidate_plans=attempts)
    _,_,mode,c,width,g,p,br=min(options,key=lambda x:x[:5])
    metrics={**p.metrics,"branches":br,"free":g.free,"auxiliaries":g.aux,"chart":c,"local_width":width,
        "mode":mode,"candidate_plans":attempts,"certificate":p.certificate["sha256"],
        "rolling_variables":g.variables-br}
    try:r,i,e=_contract(_tables(g),p)
    except (FloatingPointError,OverflowError):return dict(admitted=False,reason="arithmetic overflow",**metrics)
    lo=max(-1.,math.nextafter(r-e,-math.inf));hi=min(1.,math.nextafter(r+e,math.inf))
    if not all(map(math.isfinite,(r,i,e))) or abs(i)>e or lo>hi or hi-lo>2*tolerance:
        return dict(admitted=False,reason="certified numeric width",estimate=r,imaginary=i,error_bound=e,**metrics)
    return dict(admitted=True,estimate=(lo+hi)*.5,lower=lo,upper=hi,imaginary=i,error_bound=e,**metrics)

def observables_flow(n,gates,observables,**limits):
    """Explicit opt-in typed readout batch, with per-query documented caps."""
    gates=tuple(gates);observables=tuple(observables)
    if not 1<=len(observables)<=64:raise ValueError("bounded 1..64 query batch")
    values=[expectation_flow_portfolio(n,gates,q,**limits) for q in observables]
    return dict(admitted=all(v["admitted"] for v in values),results=values,
                selected_route="certified_native_pauli_flow",scope="Pauli expectations for basis input; not full state")
