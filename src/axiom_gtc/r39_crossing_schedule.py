"""Simultaneous CSS extraction as an exact crossing-parity coloring problem.

A CX edge has one integer time slot. Incidences at each data/ancilla wire
are all-different. For every X/Z check pair, the XOR of their relative
edge order on shared data sites must be zero; this cancels induced
ancilla couplings. No measurement simultaneous with its own gates.

The optional CP-SAT solver is only a bounded candidate generator; every
candidate is independently verified by explicit physical pullbacks.
"""
from collections import defaultdict
from itertools import combinations
from .sparse_geometry_qec import css_from_rows,support,span_basis,reduce_word,syndrome_columns
from .noisy_flagged_css import PhysicalFlagSchedule

def verify_coloring(x,z,slots,depth):
    if type(depth) is not int or depth<1:raise ValueError("depth")
    rows=tuple(("X",i,r) for i,r in enumerate(x))+tuple(("Z",i,r) for i,r in enumerate(z))
    expected={(a,i,q) for a,i,r in rows for q in support(r)}
    if set(slots)!=expected or any(type(t) is not int or not 0<=t<depth for t in slots.values()):
        raise ValueError("edge set/time range")
    bydata=defaultdict(set);byanc=defaultdict(set)
    for (a,i,q),t in slots.items():
        if t in bydata[q] or t in byanc[a,i]:raise ValueError("simultaneous incident edges")
        bydata[q].add(t);byanc[a,i].add(t)
    for i,r in enumerate(x):
        for j,s in enumerate(z):
            overlap=tuple(support(r&s))
            if len(overlap)%2 or sum(slots["X",i,q]<slots["Z",j,q] for q in overlap)%2:
                raise ValueError("crossing parity")
    return True

def low_logical_words(stabilizers,checks,n=64,half=3):
    """Enumerate all nontrivial logical support masks of weight <=2*half."""
    cols=syndrome_columns(checks,n);b=span_basis(stabilizers)
    seen=defaultdict(list);out=set()
    for w in range(half+1):
        for sites in combinations(range(n),w):
            syn=mask=0
            for q in sites:syn^=cols[q];mask|=1<<q
            for prior in seen[syn]:
                v=prior^mask
                if v and reduce_word(v,b):out.add(v)
            seen[syn].append(mask)
    return tuple(sorted(out))


def hook_constraints(x,z):
    result=[]
    for axis,rows,checks in (("X",x,z),("Z",z,x)):
        logicals=low_logical_words(rows,checks)
        for i,r in enumerate(rows):
            subsets=set()
            for l in logicals:
                m=l&r
                bits=tuple(support(m))
                for w in range(2,min(len(bits),r.bit_count()-2)+1):
                    for qs in combinations(bits,w):
                        s=sum(1<<q for q in qs)
                        subsets.add(min(s,r^s))
            for s in sorted(subsets):result.append((axis,i,s,r^s))
    return tuple(result)


def synthesize_coloring(x,z,depth,seed=0,limit=5.0,*,hooks=(),cuts=(),hint=None):
    from ortools.sat.python import cp_model
    model=cp_model.CpModel()
    rows=tuple(("X",i,r) for i,r in enumerate(x))+tuple(("Z",i,r) for i,r in enumerate(z))
    ts={(a,i,q):model.new_int_var(0,depth-1,f"t_{a}{i}_{q}") for a,i,r in rows for q in support(r)}
    data=defaultdict(list);anc=defaultdict(list)
    for (a,i,q),t in ts.items():data[q].append(t);anc[a,i].append(t)
    if max(map(len,[*data.values(),*anc.values()]))>depth:
        return None,{"status":"degree_bound","depth":depth}
    for t in (*data.values(),*anc.values()):model.add_all_different(t)
    for i,r in enumerate(x):
        for j,s in enumerate(z):
            overlap=tuple(support(r&s))
            if len(overlap)%2:raise ValueError("noncommuting check rows")
            if not overlap:continue
            bits=[]
            for q in overlap:
                b=model.new_bool_var(f"lt_{i}_{j}_{q}")
                model.add(ts["X",i,q]<ts["Z",j,q]).only_enforce_if(b)
                model.add(ts["X",i,q]>ts["Z",j,q]).only_enforce_if(b.Not())
                bits.append(b)
            # AddBoolXOr enforces odd parity; one constant true makes even.
            model.add_bool_xor([*bits,True])
    for k,(a,i,u,v) in enumerate(hooks):
        # No all-before/all-after cut for a dangerous data-hook subset.
        us=[ts[a,i,q] for q in support(u)];vs=[ts[a,i,q] for q in support(v)]
        lo1=model.new_int_var(0,depth-1,f"lo1_{k}");hi1=model.new_int_var(0,depth-1,f"hi1_{k}")
        lo2=model.new_int_var(0,depth-1,f"lo2_{k}");hi2=model.new_int_var(0,depth-1,f"hi2_{k}")
        model.add_min_equality(lo1,us);model.add_max_equality(hi1,us)
        model.add_min_equality(lo2,vs);model.add_max_equality(hi2,vs)
        model.add(hi1>lo2);model.add(hi2>lo1)
    for k,cut in enumerate(cuts):
        flips=[]
        for j,(a,i,q,r,before) in enumerate(cut):
            flag=model.new_bool_var(f"cut_{k}_{j}")
            # before is the previous relation, so flag means its reversal.
            prior=ts[a,i,q]<ts[a,i,r] if before else ts[a,i,q]>ts[a,i,r]
            reverse=ts[a,i,q]>ts[a,i,r] if before else ts[a,i,q]<ts[a,i,r]
            model.add(reverse).only_enforce_if(flag)
            model.add(prior).only_enforce_if(flag.Not())
            flips.append(flag)
        if not flips:raise ValueError("empty feedback cut")
        model.add_bool_or(flips)
    if hint is not None:
        for key,v in hint.items():model.add_hint(ts[key],v)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=int(seed)
    solver.parameters.max_deterministic_time=limit
    solver.parameters.max_time_in_seconds=20.0
    solver.parameters.randomize_search=True
    ans=solver.solve(model)
    receipt={"status":solver.status_name(ans),"depth":depth,"seed":seed,"deterministic_limit":limit,"hook_constraints":len(hooks),"feedback_cuts":len(cuts),
        "wall_seconds":solver.wall_time,"branches":solver.num_branches,"conflicts":solver.num_conflicts}
    if ans not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,receipt
    out={k:int(solver.value(v)) for k,v in ts.items()}
    verify_coloring(x,z,out,depth)
    for a,i,u,v in hooks:
        us=[out[a,i,q] for q in support(u)];vs=[out[a,i,q] for q in support(v)]
        if max(us)<min(vs) or max(vs)<min(us):raise ArithmeticError("hook cut")
    for cut in cuts:
        if not any((out[a,i,q]<out[a,i,r])!=before for a,i,q,r,before in cut):
            raise ArithmeticError("feedback cut violated")
    return out,receipt

def physical_coloring(x,z,slots,depth,*,stagger=True):
    """Compile colored incidence edges into actual prep/CX/measure ticks.

    Staggered prep occurs immediately before first CX and measurement
    immediately after last CX, removing unnecessary ancilla idle channels.
    """
    verify_coloring(x,z,slots,depth)
    c=css_from_rows(64,x,z)
    rows=tuple(("Z",i,r) for i,r in enumerate(z))+tuple(("X",i,r) for i,r in enumerate(x))
    raw=[[] for _ in range(depth+2)]
    primary=tuple((r,0) if a=="X" else (0,r) for a,i,r in rows)
    for j,(a,i,r) in enumerate(rows):
        wire=64+j;es=[(slots[a,i,q]+1,q) for q in support(r)]
        prep=min(t for t,_ in es)-1 if stagger else 0
        read=max(t for t,_ in es)+1 if stagger else depth+1
        raw[prep].append({"kind":"PREP_"+a,"wires":[wire]})
        for t,q in es:raw[t].append({"kind":"CX","wires":[wire,q] if a=="X" else [q,wire]})
        raw[read].append({"kind":"MEAS_"+a,"wires":[wire],"outcome":j})
    if any(not t for t in raw):raise ValueError("empty physical extraction tick")
    s=PhysicalFlagSchedule(c,raw,max_wire=64+len(rows),obs_limit=len(rows),correlated=True)
    certificate=s.ideal_certificate(primary)
    return s,certificate

def pack_coloring(slots):
    return [[a,i,q,t] for (a,i,q),t in sorted(slots.items())]

def unpack_coloring(items):
    result={(a,i,q):t for a,i,q,t in items}
    if len(result)!=len(items):raise ValueError("duplicate edge")
    return result
