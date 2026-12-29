"""Rank-preserving redundancy selection and explicit physical extraction."""
from random import Random
from .independent_stim_memory import _check_masks
from .css_code_sector import rank
from .noisy_flagged_css import PhysicalFlagSchedule
from .sparse_geometry_qec import support

def candidates(schedule,axis,keep,seed,draws=1024,limit=3):
    """Fixed-seed uniform search, objective data coverage not noisy truth."""
    checks=_check_masks(schedule);n=schedule.n
    ids=tuple(j for j,(b,m) in sorted(checks.items()) if b==axis)
    k=rank(tuple(checks[j][1] for j in ids))
    if type(keep) is not int or not k<=keep<=len(ids):raise ValueError("check budget")
    rng=Random(seed);unique=set();pool=[]
    for _ in range(draws):
        selected=tuple(sorted(rng.sample(ids,keep)))
        if selected in unique:continue
        unique.add(selected)
        masks=tuple(checks[j][1] for j in selected)
        if rank(masks)!=k:continue
        coverage=[0]*n
        for m in masks:
            for q in support(m):coverage[q]+=1
        if not min(coverage):continue
        score=(sum(x*x for x in coverage),max(coverage)-min(coverage),selected)
        pool.append((score,selected))
    pool.sort()
    out=[]
    for score,selected in pool:
        # Distinct geometry: at least one replaced selected row, additionally
        # prefer >=2 when feasible at this budget.
        if out and min(len(set(selected)^set(s)) for _,s in out)<4:continue
        out.append((score,selected))
        if len(out)==limit:break
    if len(out)<limit:
        for score,selected in pool:
            if selected not in [s for _,s in out]:out.append((score,selected))
            if len(out)==limit:break
    return {"draws":draws,"unique_subsets":len(unique),"rank_and_coverage_valid":len(pool),
        "selected":[{"score":sc,"slots":s} for sc,s in out]}

def physical_subset(schedule,selected):
    """Keep arbitrary rank-complete check slots and compact ancilla wires."""
    n=schedule.n;checks=_check_masks(schedule);selected=tuple(sorted(selected))
    if len(set(selected))!=len(selected) or any(j not in checks for j in selected):raise ValueError("check IDs")
    for basis,ind in (("X",schedule.code.sx),("Z",schedule.code.sz)):
        masks=tuple(checks[j][1] for j in selected if checks[j][0]==basis)
        if rank(masks)!=len(ind):raise ValueError("incomplete stabilizer rank")
    anc={}
    for op in schedule._ops:
        if op.kind=="readout":
            q=op.wires[0]
            if q in anc:raise ValueError("ancilla reuse")
            anc[q]=op.obs
    keep=sorted(q for q,j in anc.items() if j in set(selected))
    wm={q:n+i for i,q in enumerate(keep)};sm={j:i for i,j in enumerate(selected)}
    raw=[]
    for tick in schedule.ticks:
        new=[]
        for op in tick:
            if op.kind in ("idle","correlated_idle"):continue
            if any(q>=n and q not in wm for q in op.wires):continue
            e={"kind":{"cnot":"CX","prep":"PREP_"+op.basis,"readout":"MEAS_"+op.basis}[op.kind],
               "wires":[q if q<n else wm[q] for q in op.wires]}
            if op.kind=="readout":e["outcome"]=sm[op.obs]
            new.append(e)
        if new:raw.append(new)
    s=PhysicalFlagSchedule(schedule.code,raw,max_wire=n+len(keep),obs_limit=len(selected),correlated=True)
    primary=tuple((m,0) if b=="X" else (0,m) for b,m in (checks[j] for j in selected))
    cert=s.ideal_certificate(primary)
    return s,{"selected_original_slots":selected,"certificate":cert}

def permute_data(schedule,permutation):
    """Relabel all data masks and physical gates; preserve logical coordinates."""
    from .multi_css_sector import MultiCSSCode
    n=schedule.n;p=tuple(permutation)
    if len(p)!=n or sorted(p)!=list(range(n)):raise ValueError("data permutation")
    def mask(m):return sum(1<<p[q] for q in support(m))
    c=schedule.code
    newcode=MultiCSSCode(n,tuple(map(mask,c.sx)),tuple(map(mask,c.sz)),tuple(map(mask,c.lx)),tuple(map(mask,c.lz)))
    raw=[]
    for tick in schedule.ticks:
        new=[]
        for op in tick:
            if op.kind in ("idle","correlated_idle"):continue
            e={"kind":{"cnot":"CX","prep":"PREP_"+op.basis,"readout":"MEAS_"+op.basis}[op.kind],
               "wires":[p[q] if q<n else q for q in op.wires]}
            if op.kind=="readout":e["outcome"]=op.obs
            new.append(e)
        raw.append(new)
    s=PhysicalFlagSchedule(newcode,raw,max_wire=schedule.max_wire,obs_limit=schedule.obs_limit,correlated=True)
    old=_check_masks(schedule)
    cert=s.ideal_certificate(tuple((mask(m),0) if b=="X" else (0,mask(m)) for j,(b,m) in sorted(old.items())))
    if any(s.counts[k]!=schedule.counts[k] for k in ("cnot","prep","idle","readout")):
        raise ArithmeticError("resource permutation changed")
    return s,cert
