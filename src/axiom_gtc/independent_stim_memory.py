"""Independent Stim export of fixed CSS memory schedules with physical readout.

Uses explicit reset/CX/readout/idles and independent stabilizer-state
construction. Includes only the available destructive final data readout,
not an ideal terminal syndrome. Optional dependency: stim. Intended for
ordinary fixed CSS extraction schedules (not adaptive branches or cat flags).
"""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class StimMemory:
    circuit:object
    detector_slots:tuple
    boundary_slots:tuple
    check_masks:dict
    final_basis:str
    logical_masks:tuple
    logical_count:int
    rounds:int

def _wires(mask):
    return [i for i in range(mask.bit_length()) if mask>>i&1]

def _check_masks(schedule):
    """Derive check supports from literal data/ancilla CNOT incidence.
    No use of native backward fault signatures or detector_view.
    """
    active={};out={}
    for op in schedule._ops:
        if op.kind=="prep":active[op.wires[0]]=[op.basis,0]
        elif op.kind=="cnot":
            c,t=op.wires
            if c<schedule.n and t in active and active[t][0]=="Z":active[t][1]^=1<<c
            elif t<schedule.n and c in active and active[c][0]=="X":active[c][1]^=1<<t
            else:raise ValueError("unsupported non-direct CSS CNOT")
        elif op.kind=="readout":
            basis,mask=active.pop(op.wires[0])
            if basis!=op.basis or not mask or op.obs in out:raise ValueError("nonordinary check")
            out[op.obs]=(basis,mask)
    if active or set(out)!=set(range(schedule.obs_limit)):raise ValueError("noncontiguous ordinary check slots")
    return out

def _stabilizer(n,mask,basis,stim):
    chars=["I"]*n
    for i in _wires(mask):chars[i]=basis
    return stim.PauliString("+"+"".join(chars))

def _fault(c,op,pauli,stim):
    if op.kind=="readout":raise ValueError("readout override handled separately")
    target=[]
    for q,p in zip(op.wires,pauli):
        if p!="I":target.append({"X":stim.target_x,"Y":stim.target_y,"Z":stim.target_z}[p](q))
    if target:c.append("CORRELATED_ERROR",target,1.)

def export_stim_memory(schedule,axis,rounds,profile,*,joint=True,fault_override=None,final_fault=None):
    """Axis 'X' denotes X-error/Z-basis memory; 'Z' is the dual."""
    import stim
    if axis not in ("X","Z") or type(rounds) is not int or not 1<=rounds<=16:raise ValueError("memory parameters")
    if set(profile)!={"cnot","prep","readout","idle","correlated_idle"} or any(not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<.5 for p in profile.values()):raise ValueError("noise profile")
    if type(joint) is not bool or getattr(schedule,"prep_mode","flip")!="flip":raise ValueError("unsupported preparation channel or view")
    code=schedule.code;n=code.n;basis="Z" if axis=="X" else "X"
    if final_fault is not None and (type(final_fault) is not int or not 0<=final_fault<n):raise ValueError("final fault range")
    if fault_override is not None:
        if not isinstance(fault_override,(tuple,list)) or len(fault_override)!=3:raise ValueError("fault override shape")
        t,loc,pauli=fault_override
        if type(t) is not int or not 0<=t<rounds or type(loc) is not int or loc not in schedule.locations or not isinstance(pauli,str):raise ValueError("fault override location")
        op=schedule.locations[loc]
        if op.kind=="readout":valid=pauli=="FLIP"
        elif op.kind=="prep":valid=pauli==("Z" if op.basis=="X" else "X")
        elif op.kind=="idle":valid=pauli in ("X","Y","Z")
        elif op.kind=="correlated_idle":valid=pauli in ("XX","YY","ZZ")
        else:valid=len(pauli)==2 and all(c in "IXYZ" for c in pauli) and pauli!="II"
        if not valid:raise ValueError("unsupported physical fault")
    checks=_check_masks(schedule)
    logical=tuple(code.lz if axis=="X" else code.lx)
    stabs=[_stabilizer(n,x,"X",stim) for x in code.sx]+[_stabilizer(n,z,"Z",stim) for z in code.sz]+[_stabilizer(n,m,basis,stim) for m in logical]
    # Complete independent stabilizer-state initialization; no noisy encoder claim.
    tab=stim.Tableau.from_stabilizers(stabs,allow_redundant=True)
    if len(tab)!=n:raise ArithmeticError("initial stabilizer width")
    circuit=tab.to_circuit()
    slots=tuple(sorted(checks)) if joint else tuple(i for i in sorted(checks) if checks[i][0]==basis)
    boundary=tuple(i for i in sorted(checks) if checks[i][0]==basis)
    rec_prev={};measure_count=0;override_used=False
    def rec_target(number):
        return stim.target_rec(number-measure_count)
    for t in range(rounds):
        rec={}
        for tick in schedule.ticks:
            for op in tick:
                match=fault_override is not None and (t,op.location)==tuple(fault_override[:2])
                f=fault_override[2] if match else None
                if match:override_used=True
                kind=op.kind;w=list(op.wires);p=profile[kind]
                if kind=="prep":
                    circuit.append("RX" if op.basis=="X" else "R",w)
                    if p:circuit.append("Z_ERROR" if op.basis=="X" else "X_ERROR",w,p)
                elif kind=="cnot":
                    circuit.append("CX",w)
                    if p:circuit.append("DEPOLARIZE2",w,p)
                elif kind=="idle":
                    if p:circuit.append("DEPOLARIZE1",w,p)
                elif kind=="correlated_idle":
                    if p:
                        # Exactly one of XX/YY/ZZ with equal probability.
                        for j,pauli in enumerate(("X","Y","Z")):
                            tt=[{"X":stim.target_x,"Y":stim.target_y,"Z":stim.target_z}[pauli](q) for q in w]
                            circuit.append("CORRELATED_ERROR" if j==0 else "ELSE_CORRELATED_ERROR",tt,p/(3-j*p))
                elif kind=="readout":
                    if match and f!="FLIP":raise ValueError("readout fault override")
                    circuit.append("MX" if op.basis=="X" else "M",w,1-p if match else p)
                    rec[op.obs]=measure_count;measure_count+=1
                else:raise ValueError("unknown physical operation")
                if match and kind!="readout":_fault(circuit,op,f,stim)
            circuit.append("TICK")
        for slot in slots:
            rr=[rec_target(rec[slot])]
            if t:rr.append(rec_target(rec_prev[slot]))
            circuit.append("DETECTOR",rr,[float(slot),float(t)])
        rec_prev=rec
    if fault_override is not None and not override_used:raise ValueError("unvisited fault override")
    finals={}
    for i in range(n):
        p=profile["readout"];p=1-p if final_fault==i else p
        circuit.append("MX" if basis=="X" else "M",[i],p)
        finals[i]=measure_count;measure_count+=1
    for slot in boundary:
        mask=checks[slot][1]
        targets=[rec_target(rec_prev[slot])]+[rec_target(finals[i]) for i in _wires(mask)]
        circuit.append("DETECTOR",targets,[float(slot),float(rounds)])
    for k,m in enumerate(logical):
        circuit.append("OBSERVABLE_INCLUDE",[rec_target(finals[i]) for i in _wires(m)],k)
    if circuit.num_detectors!=rounds*len(slots)+len(boundary) or circuit.num_observables!=code.k:raise ArithmeticError("detector counts")
    return StimMemory(circuit,slots,boundary,checks,basis,logical,code.k,rounds)

def split_projection(joint,split):
    """Columns of the joint detector array in the split circuit's order."""
    if joint.rounds!=split.rounds or joint.boundary_slots!=split.boundary_slots:raise ValueError("incompatible projections")
    js=joint.detector_slots;ss=split.detector_slots
    return tuple(t*len(js)+js.index(i) for t in range(joint.rounds) for i in ss)+tuple(range(joint.rounds*len(js),joint.circuit.num_detectors))


def projected_dem_marginals(dem,columns=None):
    """Combine independent DEM mechanisms with identical projected parity.
    This checks the induced detector/observable distribution under the DEM
    representation; it does not assert disjoint physical fault equivalence.
    """
    lookup=None if columns is None else {j:i for i,j in enumerate(columns)}
    parity={}
    for inst in dem.flattened():
        if inst.type!="error":continue
        p=inst.args_copy()[0];d=l=0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                k=t.val if lookup is None else lookup.get(t.val)
                if k is not None:d^=1<<k
            elif t.is_logical_observable_id():l^=1<<t.val
            elif not t.is_separator():raise ValueError("unexpected DEM target")
        if d or l:parity[d,l]=parity.get((d,l),1.)*(1-2*p)
    return {k:(1-v)/2 for k,v in parity.items()}
