"""R39-B: shared Pauli flow with exact sparse affine quotient and cutset slices."""
from dataclasses import replace
from itertools import product
from functools import reduce
from hashlib import sha256
import math,json
import numpy as np
from .r39_shared_flow import (_trace,_graph,_audit,_contract,_classes,_joint,_bits,
    observables_shared_flow,Recipe)
from .r39_sparse_affine import sparse_quotient
from .r38_pauli_flow_refined import _fast_plan
from .r38_pauli_flow import _sum2
from .exact_separator_tensor import SeparatorLimit
from .continuous_heisenberg import compile_continuous
from .r37_bidirectional import _full_work,_full_batch

def _compact(n,norm,queries,basis):
    used=reduce(int.__or__,(m for _,_,m in norm),0)|reduce(int.__or__,(a|b for a,b in queries),0)
    wires=tuple(_bits(used));mp={old:new for new,old in enumerate(wires)}
    def mask(x):return sum(1<<mp[q] for q in _bits(x&used))
    gates=[];local=[]
    for op,w,support in norm:
        if op=="R":
            x,z,a=w;g=("R",mask(x),mask(z),a);s=mask(support)
        else:g=(op,*(mp[q] for q in w));s=mask(support)
        gates.append(g);local.append((g[0],tuple(g[1:]),s))
    return max(1,len(wires)),tuple(local),tuple(gates),tuple((mask(a),mask(b)) for a,b in queries),mask(basis),wires

def _affine(n,gates,queries,basis,max_table,max_live,budget,tolerance,cheap=False):
    p=compile_continuous(n,gates);rank,work=_full_work(p,queries)
    if 1<<rank>min(max_table,max_live) or work>budget:return None
    if cheap and (rank>10 or work>100_000):return None
    r=_full_batch(p,queries,basis,min(max_table,1<<20),budget,2*tolerance)
    if not r.get("admitted"):return None
    slots=r["prefix_coefficients"]
    return r["results"],dict(mode="compact-shared-affine",queries=len(queries),prefix_rank=rank,
        peak_live_entries=slots,peak_table_entries=slots,estimated_ring_products=r["prefix_work"]+r["correlation_work"],
        shared_input_factors=0,compact_wires=n,affine_work=r["prefix_work"],correlation_work=r["correlation_work"])

def _slice_graph(g,cut,ones):
    cutmask=sum(1<<j for j in cut);one_mask=sum(1<<j for j,b in zip(cut,ones) if b)
    full=(1<<g.B)-1;specs=[]
    for old in g.specs:
        lits=tuple((m&~cutmask,b^(full if (m&one_mask).bit_count()&1 else 0)) for m,b in old.lits)
        sc=tuple(j for j in old.scope if j not in cut)
        sig=tuple(tuple((b>>j)&1 for _,b in lits)+((old.param[j],) if old.kind=="iphase" else ()) for j in range(g.B))
        labels,unique=_classes(sig)
        specs.append(Recipe(sc,old.kind,lits,old.param,labels,unique))
    return replace(g,scopes=tuple(s.scope for s in specs),specs=tuple(specs))

def _slicing_plan(g,max_table,max_live,budget):
    """Fixed cutset chosen solely from overwide structural buckets."""
    # Relaxed planning allocates only symbolic scopes, never coefficient tables.
    p=_fast_plan(g.scopes,1<<4096,1<<4096,1<<4096,"degree")
    allowed=max_table.bit_length()-1
    if p.metrics["peak_separator_width"]>allowed+6:return None
    cut=[];sg=g
    for _ in range(4):
        over=[union for q,ids,output,union,out,_ in p.operations if len(union)>allowed]
        if over:
            scores={}
            for union in over:
                for q in union:scores[q]=scores.get(q,0)+len(union)-allowed
        else:
            # Class-expanded live/work cap overflow: slice the largest bucket.
            union=max((op[3] for op in p.operations),key=len,default=())
            scores={q:1 for q in union}
        if not scores:return None
        q=min(scores,key=lambda q:(-scores[q],q));cut.append(q)
        sg=_slice_graph(g,cut,[0]*len(cut))
        try:
            p=_fast_plan(sg.scopes,max_table,max_live,budget,"degree")
            stats=_audit(sg,p,max_live,budget)
            total=stats["estimated_ring_products"]*(1<<len(cut))
            if total<=budget and stats["peak_live_entries"]+(1<<len(cut))*g.B<=max_live:
                stats={**stats,"estimated_ring_products":total,"peak_live_entries":stats["peak_live_entries"]+(1<<len(cut))*g.B,
                    "independent_batch_products":stats["independent_batch_products"]*(1<<len(cut)),
                    "cut_variables":cut,"slices":1<<len(cut)}
                return tuple(cut),p,stats
        except SeparatorLimit:pass
        p=_fast_plan(sg.scopes,1<<4096,1<<4096,1<<4096,"degree")
    return None

def _contract_slices(g,p,cut):
    vals=[];labels=None
    for bits in product((0,1),repeat=len(cut)):
        sg=_slice_graph(g,cut,bits)
        now=tuple(s.labels for s in sg.specs)
        if labels is None:labels=now
        elif labels!=now:raise AssertionError("slice partition changed")
        vals.append(_contract(sg,p))
    while len(vals)>1:
        vals=[_sum2(tuple(np.stack((a,b),axis=0) for a,b in zip(vals[j],vals[j+1])),0)
              for j in range(0,len(vals),2)]
    return vals[0]

def _output(g,p,stats,cut,tolerance):
    try:r,i,e=_contract_slices(g,p,cut) if cut else _contract(g,p)
    except (FloatingPointError,OverflowError):return None
    rows=[]
    for j,(v,im,err) in enumerate(zip(r,i,e)):
        if not (g.valid>>j)&1:rows.append(dict(admitted=True,estimate=0.,lower=0.,upper=0.,error_bound=0.));continue
        v,im,err=map(float,(v,im,err));lo=max(-1.,math.nextafter(v-err,-math.inf));hi=min(1.,math.nextafter(v+err,math.inf))
        if not all(map(math.isfinite,(v,im,err))) or abs(im)>err or lo>hi or hi-lo>2*tolerance:
            rows.append(dict(admitted=False,reason="certified numeric width",estimate=v,error_bound=err))
        else:rows.append(dict(admitted=True,estimate=(lo+hi)*.5,lower=lo,upper=hi,imaginary=im,error_bound=err))
    return rows

def _joint_b(n,norm,queries,basis,max_table,max_live,max_work,tolerance):
    n,norm,gates,queries,basis,wires=_compact(n,norm,queries,basis);B=len(queries)
    budget=min(100_000_000,max_work*B)
    if n<=12:
        v=_affine(n,gates,queries,basis,max_table,max_live,budget,tolerance,cheap=True)
        if v is not None:return v
    t0=_trace(n,norm,queries,basis)
    if t0.branches<=32:
        # Compact native domain helps even the old joint route.
        v,s=_joint(n,norm,queries,basis,max_table,max_live,max_work,tolerance)
        if v is not None:return v,{**s,"compact_wires":n}
    # Exact shared affine fallback for compact but high-branch circuits.
    # This is bounded by the aggregate budget of the same scalar queries.
    edges={tuple(sorted(w)) for op,w,_ in norm if op in ("CX","CNOT","CZ","SWAP")}
    if n<=16 and t0.branches>32 and len(edges)>=n:
        v=_affine(n,gates,queries,basis,max_table,max_live,budget,tolerance)
        if v is not None:return v
    choices=[];attempts=0;refused=[]
    for rolling in (1,2):
        t=_trace(n,norm,queries,basis,rolling)
        if t.variables>4096:continue
        q,cert=sparse_quotient(t,B)
        g=_graph(q,B,"local",4);attempts+=1
        if not g.valid:return [dict(admitted=True,estimate=0.,lower=0.,upper=0.) for _ in queries],dict(
            mode="sparse-zero",queries=B,peak_live_entries=0,peak_table_entries=0,estimated_ring_products=0,**cert)
        try:
            p=_fast_plan(g.scopes,max_table,max_live,budget,"degree");stats=_audit(g,p,max_live,budget)
            choices.append((stats["estimated_ring_products"],stats["peak_live_entries"],rolling,g,p,stats,(),cert))
            if stats["estimated_ring_products"]<=250_000*B and p.metrics["peak_separator_width"]<=12:break
        except SeparatorLimit:refused.append((rolling,g,cert))
    if not choices:
        for rolling,g,cert in refused:
            s=_slicing_plan(g,max_table,max_live,budget)
            if s:
                cut,p,stats=s;choices.append((stats["estimated_ring_products"],stats["peak_live_entries"],rolling,g,p,stats,cut,cert))
    if choices:
        _,_,rolling,g,p,stats,cut,cert=min(choices,key=lambda x:x[:3])
        data=_output(g,p,stats,cut,tolerance)
        if data is not None and all(x["admitted"] for x in data):
            return data,{**stats,**cert,"mode":"sparse-rolling-"+str(rolling)+("-sliced" if cut else ""),
                "queries":B,"compact_wires":n,"branches":g.branches,"free":g.free,"auxiliaries":g.auxiliaries,
                "candidate_plans":attempts,"shared_input_factors":sum(len(s.signatures)==1 for s in g.specs),
                "separator_certificate":p.certificate["sha256"],"peak_separator_width":p.metrics["peak_separator_width"]}
    # Complete fallback to existing bounded chart, then shared state if feasible.
    v,s=_joint(n,norm,queries,basis,max_table,max_live,max_work,tolerance)
    if v is not None:return v,{**s,"compact_wires":n}
    v=_affine(n,gates,queries,basis,max_table,max_live,budget,tolerance)
    if v is not None:return v
    return None,{**s,"compact_wires":n,"sparse_attempts":attempts}

def observables_shared_portfolio(n,gates,observables,**limits):
    """R39-B explicit opt-in; route choices are structural and independently certified."""
    return observables_shared_flow(n,gates,observables,_engine=_joint_b,**limits)
