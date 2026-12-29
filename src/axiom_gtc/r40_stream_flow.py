"""Strict logical resident-budget coherent Pauli-flow contraction.

Initial factors remain exact symbolic recipes. A streamed bucket evaluates
one assignment at a time and allocates only the resulting intermediate.
Query partitions and coherent cut assignments are streamed under one cap.
"""
from dataclasses import dataclass,replace
from functools import reduce
from itertools import product
from hashlib import sha256
import json,math
import numpy as np
from .r39_shared_flow import (_normalize,_group,_trace,_graph,_classes,_bits,Recipe)
from .r39_shared_portfolio import _compact,_slice_graph
from .r39_sparse_affine import sparse_quotient
from .r38_pauli_flow import _verify_plan
from .r38_pauli_flow_refined import _fast_plan
from .exact_separator_tensor import SeparatorLimit
from .r40_stream_kernel import bucket,rotate,observable,add,REGISTER_ENTRIES,native_available
from .continuous_heisenberg import compile_continuous,certified_trig,_up,_down
from .certified_affine_state import (_support,_local_pauli,_mid_radius,_half,_norm_roundoff,_add,_prod,_gamma,_ETA)

@dataclass(frozen=True)
class Step:
    pivot:object
    ids:tuple
    output:int
    union:tuple
    out:tuple
    labels:tuple
    reps:tuple
    before:int
    after:int
    entries:int

@dataclass(frozen=True)
class Schedule:
    steps:tuple
    peak:int
    largest:int
    work:int
    reserve:int
    certificate:str

def _restrict(g,ids):
    """Select query offsets, not histories. Each coefficient class is exact."""
    def subset(v):return sum(((v>>j)&1)<<i for i,j in enumerate(ids))
    specs=[]
    for old in g.specs:
        lits=tuple((m,subset(b)) for m,b in old.lits)
        param=tuple(old.param[j] for j in ids) if old.kind=="iphase" else old.param
        sig=tuple(tuple((b>>j)&1 for _,b in lits)+((param[j],) if old.kind=="iphase" else ()) for j in range(len(ids)))
        labels,unique=_classes(sig)
        specs.append(Recipe(old.scope,old.kind,lits,param,labels,unique))
    return replace(g,specs=tuple(specs),B=len(ids),valid=subset(g.valid))

def _join(active,ids,B):
    signatures=tuple(tuple(active[j][1][i] for j in ids) for i in range(B))
    labels,unique=_classes(signatures)
    reps=tuple(labels.index(c) for c in range(len(unique)))
    return labels,reps

def _schedule(g,p,cap,table_cap,work_cap,reserve):
    active={j:(r.scope,r.labels,0) for j,r in enumerate(g.specs)}
    live=0;peak=reserve+REGISTER_ENTRIES;largest=0;work=0;steps=[]
    ops=[(q,ids,output,union,out) for q,ids,output,union,out,_ in p.operations]
    final=max([len(g.specs)]+[x[2]+1 for x in ops])
    ops.append((None,tuple(p.residual),final,(),()))
    for q,ids,output,union,out in ops:
        labels,reps=_join(active,ids,g.B)
        entries=len(reps)*(1<<len(out));before=live
        work+=entries*max(1,len(ids))*(1 if q is None else 2)
        peak=max(peak,reserve+REGISTER_ENTRIES+live+entries);largest=max(largest,entries)
        if peak>cap or entries>table_cap or work>work_cap:raise SeparatorLimit("resident/output/work budget")
        for j in ids:live-=active.pop(j)[2]
        live+=entries;active[output]=(out,labels,entries)
        steps.append(Step(q,ids,output,union,out,labels,reps,before,live,entries))
    peak=max(peak,reserve+REGISTER_ENTRIES+live+g.B)
    if peak>cap:raise SeparatorLimit("readout extraction budget")
    cert=sha256(json.dumps([(s.pivot,s.ids,s.output,s.union,s.out,s.labels,s.reps,s.before,s.after,s.entries)
        for s in steps],separators=(",",":")).encode()).hexdigest()
    result=Schedule(tuple(steps),peak,largest,work,reserve,cert)
    if not verify_schedule(g,p,result,cap,table_cap,work_cap):raise AssertionError("liveness/partition certificate")
    return result

def verify_schedule(g,p,plan,cap,table_cap,work_cap):
    """Replay exact bucket membership, query equivalence and resident sizes."""
    if len(plan.steps)!=len(p.operations)+1:return False
    active={}
    for j,r in enumerate(g.specs):
        if len(r.labels)!=g.B or not r.signatures:return False
        for i,k in enumerate(r.labels):
            if not 0<=k<len(r.signatures):return False
            want=tuple((b>>i)&1 for _,b in r.lits)+((r.param[i],) if r.kind=="iphase" else ())
            if r.signatures[k]!=want:return False
        active[j]=(set(r.scope),r.labels,0)
    peak=plan.reserve+REGISTER_ENTRIES;largest=work=0
    for j,s in enumerate(plan.steps):
        if j==len(p.operations):
            if s.pivot is not None or set(s.ids)!=set(active) or s.union or s.out:return False
        else:
            q,ids,outid,union,out,_=p.operations[j]
            if (s.pivot,s.ids,s.output,s.union,s.out)!=(q,ids,outid,union,out):return False
            if set(s.ids)!={i for i,(sc,_,_) in active.items() if q in sc}:return False
            joined=set().union(*(active[i][0] for i in s.ids))
            if set(s.union)!=joined or set(s.out)!=joined-{q}:return False
        if s.output in active:return False
        if any(not 0<=r<g.B for r in s.reps) or len(s.labels)!=g.B:return False
        if set(s.labels)!=set(range(len(s.reps))):return False
        by_signature={};by_label={}
        for i in range(g.B):
            if s.labels[s.reps[s.labels[i]]]!=s.labels[i]:return False
            sig=tuple(active[f][1][i] for f in s.ids);label=s.labels[i]
            if sig in by_signature and by_signature[sig]!=label:return False
            if label in by_label and by_label[label]!=sig:return False
            by_signature[sig]=label;by_label[label]=sig
        live=sum(v[2] for v in active.values())
        entries=len(s.reps)*(1<<len(s.out));peak=max(peak,plan.reserve+REGISTER_ENTRIES+live+entries)
        largest=max(largest,entries);work+=entries*max(1,len(s.ids))*(1 if s.pivot is None else 2)
        if live!=s.before or entries!=s.entries:return False
        for i in s.ids:del active[i]
        active[s.output]=(set(s.out),s.labels,entries)
        if sum(v[2] for v in active.values())!=s.after:return False
    if len(active)!=1 or any(v[0] for v in active.values()):return False
    peak=max(peak,plan.reserve+REGISTER_ENTRIES+sum(v[2] for v in active.values())+g.B)
    return (peak,largest,work)==(plan.peak,plan.largest,plan.work) and peak<=cap and largest<=table_cap and work<=work_cap

def _execute(g,p,plan,cap,table_cap,work_cap,use_native):
    if not verify_schedule(g,p,plan,cap,table_cap,work_cap):raise AssertionError("invalid schedule")
    active={i:(r.scope,r.labels,r,None) for i,r in enumerate(g.specs)};peak=plan.reserve+REGISTER_ENTRIES
    live=0
    for s in plan.steps:
        if live!=s.before:raise AssertionError("resident ledger")
        needed=live+s.entries+plan.reserve+REGISTER_ENTRIES
        if needed>cap:raise SeparatorLimit("runtime resident cap")
        peak=max(peak,needed)
        inputs=[active[j] for j in s.ids]
        result=bucket(inputs,s.union,s.out,s.pivot,s.reps,use_native=use_native)
        if result.shape!=(len(s.reps),1<<len(s.out),3) or result.size//3!=s.entries:raise AssertionError("bucket result")
        # No numeric recipe was allocated. Release consumed intermediate tables.
        del inputs
        for j in s.ids:
            old=active.pop(j);table=old[3]
            if table is not None:live-=table.size//3
            del old,table
        active[s.output]=(s.out,s.labels,None,result);live+=s.entries
        del result
        if live!=s.after:raise AssertionError("runtime liveness certificate")
    _,labels,_,table=next(iter(active.values()))
    peak=max(peak,live+g.B+plan.reserve+REGISTER_ENTRIES)
    if peak!=plan.peak or peak>cap:raise AssertionError("readout extraction")
    return table[np.asarray(labels),0,:],peak

def _plan_chunks(g,p,cap,table_cap,work_cap,reserve,cut_length):
    chunks=[];start=0;total=0
    while start<g.B:
        best=None
        for stop in range(g.B,start,-1):
            ids=tuple(range(start,stop));sg=_restrict(g,ids)
            extra=(cut_length+3)*len(ids) if cut_length else 0
            try:s=_schedule(sg,p,cap,table_cap,work_cap,reserve+extra)
            except SeparatorLimit:continue
            work=s.work*(1<<cut_length)
            if total+work<=work_cap:
                best=(ids,s,work);break
        if best is None:return None
        chunks.append(best);start=best[0][-1]+1;total+=best[2]
    return chunks,total

@dataclass
class Choice:
    graph:object
    plan:object
    chunks:list
    work:int
    cut:tuple
    peak:int
    largest:int
    mode:str
    quotient:dict

def _choice(g,cap,table_cap,work_cap,reserve,mode,quotient):
    # All planner tables here are scopes, not coefficient allocations.
    p=_fast_plan(g.scopes,1<<4096,1<<4096,1<<4096,"degree")
    def possible(plan,extra):
        max_output=1<<max(0,plan.metrics["peak_separator_width"]-1)
        return max_output<=min(table_cap,cap-reserve-REGISTER_ENTRIES-extra) and plan.metrics["estimated_ring_products"]<=work_cap
    chunks=_plan_chunks(g,p,cap,table_cap,work_cap,reserve,0) if possible(p,0) else None
    if chunks:
        rows,work=chunks
        return Choice(g,p,rows,work,(),max(s.peak for _,s,_ in rows),max(s.largest for _,s,_ in rows),mode,quotient)
    # Exact cutset: target largest symbolic buckets. Slices are fully summed.
    allowed=max(1,min(cap-reserve-REGISTER_ENTRIES,table_cap)).bit_length()
    if p.metrics["peak_separator_width"]>allowed+8:return None
    cut=[]
    for step in range(6):
        over=[op[3] for op in p.operations if len(op[3])>=allowed]
        if not over:over=[max((op[3] for op in p.operations),key=len,default=())]
        scores={}
        for union in over:
            for q in union:scores[q]=scores.get(q,0)+max(1,len(union)-allowed+1)
        if not scores:return None
        q=min(scores,key=lambda q:(-scores[q],q));cut.append(q)
        sg=_slice_graph(g,cut,[0]*len(cut))
        p=_fast_plan(sg.scopes,1<<4096,1<<4096,1<<4096,"degree")
        chunks=_plan_chunks(sg,p,cap,table_cap,work_cap,reserve,len(cut)) if possible(p,len(cut)+3) else None
        if chunks:
            rows,work=chunks
            return Choice(g,p,rows,work,tuple(cut),max(s.peak for _,s,_ in rows),max(s.largest for _,s,_ in rows),mode+"-sliced",quotient)
    return None

def _combine(a,b):
    if a.shape!=b.shape:raise AssertionError("slice accumulator shape")
    out=np.empty_like(a)
    for j in range(len(a)):out[j]=add(tuple(map(float,a[j])),tuple(map(float,b[j])))
    return out

def _run(choice,cap,table_cap,work_cap,tolerance,use_native):
    g=choice.graph;rows=[None]*g.B;peak=0;certs=[]
    for ids,schedule,work in choice.chunks:
        sg=_restrict(g,ids)
        if not choice.cut:
            v,seen=_execute(sg,choice.plan,schedule,cap,table_cap,work_cap,use_native)
            peak=max(peak,seen)
        else:
            pending={};labels=None
            for bits in product((0,1),repeat=len(choice.cut)):
                sliced=_slice_graph(sg,choice.cut,bits)
                current=tuple(r.labels for r in sliced.specs)
                if labels is None:labels=current
                elif current!=labels:raise AssertionError("slice query partition changed")
                value,seen=_execute(sliced,choice.plan,schedule,cap,table_cap,work_cap,use_native)
                peak=max(peak,seen);level=0
                while level in pending:
                    old=pending.pop(level);value=_combine(old,value);del old;level+=1
                pending[level]=value
            if len(pending)!=1:raise AssertionError("balanced slice sum")
            v=next(iter(pending.values()))
        certs.append(schedule.certificate)
        for j,(r,i,e) in zip(ids,v):
            if not g.valid>>j&1:rows[j]=dict(admitted=True,estimate=0.,lower=0.,upper=0.);continue
            r,i,e=map(float,(r,i,e));lo=max(-1.,math.nextafter(r-e,-math.inf));hi=min(1.,math.nextafter(r+e,math.inf))
            if not all(map(math.isfinite,(r,i,e))) or abs(i)>e or lo>hi or hi-lo>2*tolerance:
                rows[j]=dict(admitted=False,reason="certified interval width")
            else:rows[j]=dict(admitted=True,estimate=(lo+hi)*.5,lower=lo,upper=hi,imaginary=i,error_bound=e)
        del v
        if choice.cut:del pending,value
    return rows,dict(mode=choice.mode,peak_live_entries=peak,peak_table_entries=choice.largest,
        estimated_ring_products=choice.work,cut_variables=list(choice.cut),slices=1<<len(choice.cut),
        query_chunks=[len(ids) for ids,_,_ in choice.chunks],certificate=sha256("".join(certs).encode()).hexdigest(),
        branches=g.branches,variables=g.variables,input_recipes=len(g.specs),**choice.quotient)

def _affine(n,gates,queries,basis,cap,table_cap,budget,reserve,tolerance,use_native,cheap=False):
    p=compile_continuous(n,gates);rows,gens=_support(p);rank=len(gens);size=1<<rank
    peak=size+reserve+REGISTER_ENTRIES
    work=size*(2*len(p.rotations)+len(queries))
    if size>table_cap or peak>cap or work>budget or rank>20:return None
    if cheap and (rank>10 or work>100_000):return None
    state=np.zeros((size,2),dtype=np.float64);state[0,0]=1.;error=0.
    try:
        for ps,a in p.rotations:
            u,v,phase=_local_pauli(ps,rows,gens,basis)
            C,S=certified_trig(_half(a));c,dc=_mid_radius(C);s,ds=_mid_radius(S)
            rotate(state,u,v,phase,c,s,use_native=use_native)
            error=_norm_roundoff(error,c,s,dc,ds,size)
        norm=_add(1.,error);norm2=_prod(norm,norm)
        numeric=_add(_prod(_gamma(2*size+4),norm2),_prod(32.*size,_ETA))
        radius=_add(_add(_prod(2.,error),_prod(error,error)),numeric)
        out=[]
        for x,z in queries:
            ps,sign=p.observable(x,z);q=_local_pauli(ps,rows,gens,basis)
            if q is None:out.append(dict(admitted=True,estimate=0.,lower=0.,upper=0.));continue
            v=observable(state,*q,sign,use_native=use_native);lo=max(-1.,_down(v-radius));hi=min(1.,_up(v+radius))
            if lo>hi or hi-lo>2*tolerance:out.append(dict(admitted=False,reason="certified state width"))
            else:out.append(dict(admitted=True,lower=lo,upper=hi,estimate=lo+(hi-lo)/2,error_bound=radius))
    except (ArithmeticError,FloatingPointError):return None
    return out,dict(mode="inplace-shared-affine",peak_live_entries=peak,peak_table_entries=size,
        estimated_ring_products=work,rank=rank,state_error=error,query_chunks=[len(queries)])

def _group_route(n,norm,queries,basis,cap,table_cap,budget,reserve,tolerance,use_native):
    n,norm,gates,queries,basis,wires=_compact(n,norm,queries,basis);B=len(queries)
    if n<=12:
        a=_affine(n,gates,queries,basis,cap,table_cap,budget,reserve,tolerance,use_native,True)
        if a is not None:return a
    t0=_trace(n,norm,queries,basis)
    if t0.branches>1024:return None,dict(reason="branch cap")
    edges={tuple(sorted(w)) for op,w,_ in norm if op in ("CX","CNOT","CZ","SWAP")}
    if n<=16 and t0.branches>32 and len(edges)>=n:
        a=_affine(n,gates,queries,basis,cap,table_cap,budget,reserve,tolerance,use_native)
        if a is not None:return a
    modes=("global","sparse-1","sparse-2") if t0.branches<=32 else ("sparse-1","sparse-2","global")
    choices=[];attempts=0
    for mode in modes:
        attempts+=1;cert={}
        if mode=="global":g=_graph(t0,B,"terminal-high",7)
        else:
            t=_trace(n,norm,queries,basis,int(mode[-1]))
            if t.variables>4096:continue
            q,cert=sparse_quotient(t,B);g=_graph(q,B,"local",4)
        if not g.valid:return [dict(admitted=True,estimate=0.,lower=0.,upper=0.) for _ in queries],dict(
            mode="zero",peak_live_entries=reserve,peak_table_entries=0,estimated_ring_products=0,query_chunks=[B])
        ch=_choice(g,cap,table_cap,budget,reserve,mode,cert)
        if ch:
            choices.append(ch)
            if ch.work<=250_000*B and not ch.cut:break
    if choices:
        selected=min(choices,key=lambda ch:(ch.work,ch.peak,len(ch.cut),ch.mode))
        try:v,s=_run(selected,cap,table_cap,budget,tolerance,use_native)
        except (ArithmeticError,FloatingPointError):v=None
        if v is not None and all(x["admitted"] for x in v):return v,{**s,"compact_wires":n,"candidate_plans":attempts}
    a=_affine(n,gates,queries,basis,cap,table_cap,budget,reserve,tolerance,use_native)
    if a is not None:return a
    return None,dict(reason="strict resident/output/work cap",candidate_plans=attempts,compact_wires=n)

def observables_streamed_flow(n,gates,observables,*,basis=0,max_table_entries=1<<16,
    max_live_entries=1<<19,max_work=12_000_000,tolerance=1e-8,max_group=12,use_native=True):
    """Strict bounded explicit opt-in route. No eager fallback bypasses cap.

    Logical resident entries include held batch results, all intermediate
    coefficients, freshly allocated output and conservative scalar registers.
    Recipe metadata and process RSS are separate. Work cap per scalar query;
    aggregate group cap is min(100M, per-query allowance times group size).
    """
    if type(n) is not int or not 1<=n<=256 or type(basis) is not int or not 0<=basis<1<<n:raise ValueError("width or basis")
    gates=tuple(gates);obs=tuple(tuple(x) for x in observables)
    if len(gates)>20_000 or not 1<=len(obs)<=64 or not 2<=max_group<=16:raise ValueError("gate/query/group cap")
    if any(len(q)!=2 or any(type(x) is not int or not 0<=x<1<<n for x in q) for q in obs):raise ValueError("observable")
    if not (0<tolerance<=1 and 2<=max_table_entries<=1<<20 and max_table_entries<=max_live_entries<=1<<22 and 1<=max_work<=100_000_000):raise ValueError("limits")
    reserve=len(obs)
    if reserve+REGISTER_ENTRIES>=max_live_entries:
        return dict(admitted=False,results=[dict(admitted=False,reason="batch reserve cap") for _ in obs],
            selected_route="strict_streamed_pauli_flow",peak_live_entries=0,peak_table_entries=0,estimated_ring_products=0,attempts=[])
    norm=_normalize(n,gates);ordered=tuple(dict.fromkeys(obs));groups,cones=_group(norm,ordered,max_group)
    rows={};attempts=[]
    def execute(group):
        union=reduce(int.__or__,(cones[j] for j in group),0);sub=tuple(norm[j] for j in _bits(union));B=len(group)
        data,stats=_group_route(n,sub,[ordered[j] for j in group],basis,max_live_entries,max_table_entries,
            min(100_000_000,max_work*B),reserve,tolerance,use_native)
        attempts.append(dict(queries=B,admitted=sum(r["admitted"] for r in data) if data else 0,retained_gates=len(sub),**stats))
        if data is not None:
            for j,v in zip(group,data):rows[j]=v
        elif B>1:
            # Scalar recomputation remains strictly bounded, not R39 fallback.
            for j in group:execute((j,))
        else:rows[group[0]]=dict(admitted=False,reason=stats["reason"])
    for group in groups:execute(group)
    mapping={q:rows[j] for j,q in enumerate(ordered)};values=[dict(mapping[q]) for q in obs]
    peak=max((a.get("peak_live_entries",0) for a in attempts),default=0)
    if peak>max_live_entries:raise AssertionError("resident cap exceeded")
    return dict(admitted=all(v["admitted"] for v in values),results=values,selected_route="strict_streamed_pauli_flow",
        scope="Pauli expectations; logical resident coefficients, not RSS",native=bool(use_native and native_available()),
        memory_budget=max_live_entries,peak_live_entries=peak,peak_table_entries=max((a.get("peak_table_entries",0) for a in attempts),default=0),
        estimated_ring_products=sum(a.get("estimated_ring_products",0) for a in attempts),unique_queries=len(ordered),
        deduplicated=len(obs)-len(ordered),attempts=attempts)
