"""Steady-state CSS extraction with independently checked boundary timing.

The schedule is independent of the chosen memory basis.  The only change
to syndrome physics is the explicit merging of adjacent boundary read/reset
ticks and the last readout of data with ancilla measurements.  This assumes
measure/reset may occupy a single device tick (not a hardware claim).
All CNOT, reset and readout noise mechanisms remain; idle channels are
recomputed from physical lifetimes, not removed after sampling.
"""
from collections import Counter
import math
from .independent_stim_memory import StimMemory,_check_masks,_stabilizer,_wires
from .noisy_flagged_css import PhysicalFlagSchedule
from .css_code_sector import rank


def reduce_redundant_checks(schedule, keep_per_axis):
    """Retain all independent checks and coverage-balanced redundant checks.

    Returns a newly certified schedule with compact ancilla allocation and
    contiguous outcome slots.  Requires a one-ancilla-per-check schedule;
    flags and ancilla reuse are deliberately refused.
    """
    checks=_check_masks(schedule)
    n=schedule.n;c=schedule.code
    if type(keep_per_axis) is not int or keep_per_axis<max(len(c.sx),len(c.sz)):
        raise ValueError("check rank")
    selected=set()
    for basis,independent in (("X",c.sx),("Z",c.sz)):
        ids=[j for j,(b,m) in checks.items() if b==basis]
        if keep_per_axis>len(ids):raise ValueError("check count")
        prim={j for j in ids if checks[j][1] in independent}
        if len(prim)!=len(independent):raise ValueError("missing independent rows")
        chosen=set(prim);coverage=[0]*n
        for j in chosen:
            for q in _wires(checks[j][1]):coverage[q]+=1
        while len(chosen)<keep_per_axis:
            def key(j):
                bits=_wires(checks[j][1])
                # Minimize incremental squared coverage; stable tie-break.
                return (sum(2*coverage[q]+1 for q in bits),j)
            j=min((j for j in ids if j not in chosen),key=key)
            chosen.add(j)
            for q in _wires(checks[j][1]):coverage[q]+=1
        if rank(tuple(checks[j][1] for j in chosen))!=len(independent):
            raise ArithmeticError("selected checks lost rank")
        selected.update(chosen)
    ancillas={}
    for op in schedule._ops:
        if op.kind=="readout":
            q=op.wires[0]
            if q in ancillas:raise ValueError("ancilla reuse")
            ancillas[q]=op.obs
    if len(ancillas)!=len(checks):raise ValueError("not one ancilla per check")
    kept=sorted(q for q,j in ancillas.items() if j in selected)
    wiremap={q:n+i for i,q in enumerate(kept)}
    # Primary outcomes preserve the original order; append retained dependent rows.
    slotmap={j:i for i,j in enumerate(sorted(selected))}
    raw=[]
    for tick in schedule.ticks:
        new=[]
        for op in tick:
            if op.kind in ("idle","correlated_idle"):continue
            if any(q>=n and q not in wiremap for q in op.wires):continue
            e={"kind":{"cnot":"CX","prep":"PREP_"+op.basis,"readout":"MEAS_"+op.basis}[op.kind],
               "wires":[q if q<n else wiremap[q] for q in op.wires]}
            if op.kind=="readout":e["outcome"]=slotmap[op.obs]
            new.append(e)
        if new:raw.append(new)
    reduced=PhysicalFlagSchedule(c,raw,max_wire=n+len(kept),obs_limit=len(selected),correlated=True)
    primary=tuple((m,0) if b=="X" else (0,m) for b,m in (checks[j] for j in sorted(selected)))
    cert=reduced.ideal_certificate(primary)
    return reduced,{"selected_original_slots":sorted(selected),"certificate":cert}


def _round_ticks(schedule,rounds,fused):
    ticks=[]
    for r in range(rounds):
        group=[[(r,o) for o in tick if o.kind not in ("idle","correlated_idle")] for tick in schedule.ticks]
        if not all(group):raise ValueError("empty physical tick")
        if fused and ticks:
            end,start=ticks[-1],group[0]
            if not all(o.kind=="readout" for _,o in end) or not all(o.kind=="prep" for _,o in start):
                raise ValueError("boundary is not read/prep only")
            read={o.wires[0]:o.basis for _,o in end}
            prep={o.wires[0]:o.basis for _,o in start}
            if any(read[q]!=prep[q] for q in read.keys()&prep.keys()):
                raise ValueError("incompatible measurement/reset basis")
            ticks[-1]=end+start;group=group[1:]
        ticks.extend(group)
    return ticks


def export_steady_memory(schedule,axis,rounds,profile,*,joint=False,fused=True,fold_final=True):
    """Actual Stim memory circuit, with explicit noise after each physical gate.

    Axis 'X' denotes X-error/Z-basis memory.  Final data readout folding is
    valid only on a final readout-only tick, because all data interactions
    must have completed. Read/reset merging uses MR/MRX with independently
    applied preparation flip. No ideal terminal syndrome is added.
    """
    import stim
    if axis not in ("X","Z") or type(rounds) is not int or not 1<=rounds<=16:
        raise ValueError("memory parameters")
    if set(profile)!={"cnot","prep","idle","readout","correlated_idle"} or any(
        not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<.5 for p in profile.values()):
        raise ValueError("noise profile")
    if profile["correlated_idle"]!=0:
        raise ValueError("correlated idle channel not implemented for merged boundaries")
    if getattr(schedule,"prep_mode","flip")!="flip":raise ValueError("prep channel")
    if not all(type(v) is bool for v in (joint,fused,fold_final)):raise ValueError("boolean flags")
    checks=_check_masks(schedule)
    code=schedule.code;n=code.n;basis="Z" if axis=="X" else "X"
    logical=tuple(code.lz if axis=="X" else code.lx)
    stabs=[_stabilizer(n,x,"X",stim) for x in code.sx]+[_stabilizer(n,z,"Z",stim) for z in code.sz]+[
        _stabilizer(n,m,basis,stim) for m in logical]
    circuit=stim.Tableau.from_stabilizers(stabs,allow_redundant=True).to_circuit()
    slots=tuple(sorted(checks)) if joint else tuple(j for j in sorted(checks) if checks[j][0]==basis)
    boundary=tuple(j for j in sorted(checks) if checks[j][0]==basis)
    ticks=_round_ticks(schedule,rounds,fused)
    if fold_final and not all(o.kind=="readout" for _,o in ticks[-1]):
        raise ValueError("terminal readout cannot fold")
    active=set(range(n));rec={};finals={};measure_count=0;counts=Counter()
    def read_data():
        nonlocal measure_count
        for q in range(n):
            circuit.append("MX" if basis=="X" else "M",[q],profile["readout"])
            finals[q]=measure_count;measure_count+=1
            counts["final_data_readout"]+=1
    for i,group in enumerate(ticks):
        touched=set();pending={o.wires[0]:(r,o) for r,o in group if o.kind=="prep"}
        merged=set()
        for r,o in group:
            w=list(o.wires)
            if o.kind=="prep" and w[0] in merged:continue
            if any(q in touched for q in w):raise ValueError("physical tick conflict")
            touched.update(w)
            p=profile[o.kind]
            if o.kind=="prep":
                q=w[0]
                if q in active:raise ValueError("prep active")
                active.add(q)
                circuit.append("RX" if o.basis=="X" else "R",w)
                if p:circuit.append("Z_ERROR" if o.basis=="X" else "X_ERROR",w,p)
                counts["prep"]+=1
            elif o.kind=="readout":
                q=w[0]
                if q not in active:raise ValueError("read inactive")
                rec[r,o.obs]=measure_count;measure_count+=1
                counts["readout"]+=1
                if q in pending:
                    r2,o2=pending[q]
                    if r2!=r+1 or o2.basis!=o.basis:raise ValueError("read-reset ordering")
                    circuit.append("MRX" if o.basis=="X" else "MR",w,p)
                    if profile["prep"]:circuit.append("Z_ERROR" if o.basis=="X" else "X_ERROR",w,profile["prep"])
                    merged.add(q);counts["prep"]+=1;counts["merge_read_reset"]+=1
                else:
                    circuit.append("MX" if o.basis=="X" else "M",w,p)
                    active.remove(q)
            elif o.kind=="cnot":
                if not set(w)<=active:raise ValueError("CNOT inactive")
                circuit.append("CX",w)
                if p:circuit.append("DEPOLARIZE2",w,p)
                counts["cnot"]+=1
            else:raise ValueError("unexpected gate")
        if fold_final and i==len(ticks)-1:
            if touched.intersection(range(n)):raise ValueError("terminal conflict")
            read_data();touched.update(range(n))
        for q in sorted(active-touched):
            if profile["idle"]:circuit.append("DEPOLARIZE1",[q],profile["idle"])
            counts["idle"]+=1
        circuit.append("TICK")
    if active!=set(range(n)):raise ValueError("ancilla lifetime unclosed")
    if not fold_final:read_data()
    def rtarget(j):return stim.target_rec(j-measure_count)
    for r in range(rounds):
        for j in slots:
            rr=[rtarget(rec[r,j])]
            if r:rr.append(rtarget(rec[r-1,j]))
            circuit.append("DETECTOR",rr,[float(j),float(r)])
    for j in boundary:
        mask=checks[j][1]
        circuit.append("DETECTOR",[rtarget(rec[rounds-1,j])]+[rtarget(finals[q]) for q in _wires(mask)],
                       [float(j),float(rounds)])
    for k,m in enumerate(logical):
        circuit.append("OBSERVABLE_INCLUDE",[rtarget(finals[q]) for q in _wires(m)],k)
    if circuit.num_detectors!=rounds*len(slots)+len(boundary) or circuit.num_observables!=code.k:
        raise ArithmeticError("detector counts")
    counts.update({"extraction_ticks":len(ticks),"total_wires":schedule.max_wire})
    return StimMemory(circuit,slots,boundary,checks,basis,logical,code.k,rounds),dict(counts)
