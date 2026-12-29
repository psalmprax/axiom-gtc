"""Extend frozen R38 boundary exporter by explicit same-Pauli idle-pair noise.

For every physical idle data pair on the same 8-wide index grid used in
PhysicalFlagSchedule, apply one of XX/YY/ZZ with equal conditional chance.
The actual sampler receives mutually exclusive correlated channels.
The independent decoder DEM approximates disjoint-error mixtures when
correlation is nonzero; that approximation is not used for sampling.
"""
from dataclasses import replace
from .r38_steady_memory import export_steady_memory

def export_r39_memory(schedule,axis,rounds,profile,*,joint=False):
    import stim
    p=profile["correlated_idle"]
    if not isinstance(p,(int,float)) or not 0<=p<.5:raise ValueError("correlated probability")
    if p and not profile["idle"]:raise ValueError("positive idle noise needed to expose idle locations")
    old,resources=export_steady_memory(schedule,axis,rounds,{**profile,"correlated_idle":0.},joint=joint)
    if not p:return old,{**resources,"correlated_idle_pairs":0}
    out=stim.Circuit();idle=set();count=0;seen_tick=False
    for ins in old.circuit.flattened():
        if ins.name=="DEPOLARIZE1":
            if ins.gate_args_copy()!=[profile["idle"]]:raise ValueError("unexpected one-qubit noise")
            idle.update(t.value for t in ins.targets_copy() if t.value<schedule.n)
            out.append(ins)
        elif ins.name=="TICK":
            for q in sorted(idle):
                for v in (q+1,q+8):
                    if v not in idle or not (v==q+8 or q//8==v//8):continue
                    for j,pauli in enumerate(("X","Y","Z")):
                        target={"X":stim.target_x,"Y":stim.target_y,"Z":stim.target_z}[pauli]
                        out.append("CORRELATED_ERROR" if j==0 else "ELSE_CORRELATED_ERROR",[target(q),target(v)],p/(3-j*p))
                    count+=1
            idle.clear();seen_tick=True;out.append(ins)
        else:out.append(ins)
    if idle or not seen_tick:raise ValueError("unfinished idle tick")
    if out.num_detectors!=old.circuit.num_detectors or out.num_observables!=old.circuit.num_observables:
        raise ArithmeticError("detector counts changed")
    return replace(old,circuit=out),{**resources,"correlated_idle_pairs":count}
