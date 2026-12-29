"""Independent packed symplectic fault signatures for nonadaptive Clifford memory.

Columns are detector and measured-logical parity responses to literal
physical Pauli/readout alternatives. This is a fixed memory protocol,
not a complete quantum-output logical channel or general recovery SDP.
No Stim detector-error-model/explainer is used to construct the matrix.
"""
from dataclasses import dataclass
from itertools import product

_PAULI="IXYZ"
@dataclass(frozen=True)
class FaultColumn:
    instruction:int
    start:int
    end:int
    location:tuple
    qubits:tuple
    paulis:str
    detector:int
    logical:int

def construct(circuit):
    """Propagate binary X/Z response rows backward through literal Clifford operations.

    Supports destructive measurement or measurement followed by reset,
    independent measurement flips, MR/MRX/MRY, and physical depolarizing
    or categorical Pauli noise. Refuses unsupported live nonreset
    measurement. Entangling/reset gates are propagated algebraically.
    """
    instructions=list(circuit.flattened());nd=circuit.num_detectors;nl=circuit.num_observables;n=circuit.num_qubits
    measures={"M","MX","MY","MR","MRX","MRY"}
    rec=[];di=0
    for op in instructions:
        name=op.name
        if name in measures:
            if any(not t.is_qubit_target for t in op.targets_copy()):raise ValueError("non-qubit measurement")
            rec.extend([0]*len(op.targets_copy()))
        elif name in ("DETECTOR","OBSERVABLE_INCLUDE"):
            bit=di if name=="DETECTOR" else nd+int(op.gate_args_copy()[0])
            if name=="DETECTOR":di+=1
            if not 0<=bit<nd+nl:raise ValueError("detector/logical index")
            for t in op.targets_copy():
                if not t.is_measurement_record_target:raise ValueError("non-record target")
                i=len(rec)+t.value
                if not 0<=i<len(rec):raise ValueError("record range")
                rec[i]^=1<<bit
    if di!=nd or len(rec)!=circuit.num_measurements:raise ArithmeticError("record count")
    # Group mutually exclusive E/ELSE outcomes by original instruction.
    group={};start=None
    for i,op in enumerate(instructions):
        if op.name in ("E","CORRELATED_ERROR"):start=i;group[i]=i
        elif op.name=="ELSE_CORRELATED_ERROR":
            if start is None:raise ValueError("orphan ELSE")
            group[i]=start
        else:start=None;group[i]=i
    x=[0]*n;z=[0]*n;mc=len(rec);cols=[];basis=[]
    low=(1<<nd)-1
    def response(q,p):return (x[q] if p in "XY" else 0)^(z[q] if p in "ZY" else 0)
    def emit(i,a,b,q,p,v,loc=None):
        cols.append(FaultColumn(i,a,b,loc or (i,a,b),tuple(q),p,v&low,v>>nd))
    def coordinate(i,a,b,q,p,v):
        basis.append(FaultColumn(i,a,b,(i,a,b),(q,),p,v&low,v>>nd))
    noise_names={"DEPOLARIZE1","DEPOLARIZE2","X_ERROR","Y_ERROR","Z_ERROR","E","CORRELATED_ERROR","ELSE_CORRELATED_ERROR"}
    # Ignore arbitrary ideal encoder gates before the first physical noise.
    first=min((i for i,o in enumerate(instructions) if o.name in noise_names or
               o.name in measures and any(o.gate_args_copy())),default=0)
    for i in range(len(instructions)-1,first-1,-1):
        op=instructions[i];name=op.name;ts=op.targets_copy();args=op.gate_args_copy();qs=[t.value for t in ts]
        if name in ("DETECTOR","OBSERVABLE_INCLUDE","TICK","QUBIT_COORDS","SHIFT_COORDS"):continue
        if name in ("DEPOLARIZE1","DEPOLARIZE2") or name in ("X_ERROR","Y_ERROR","Z_ERROR"):
            if not args or args[0]<=0:continue
            w=2 if name=="DEPOLARIZE2" else 1
            if len(qs)%w:raise ValueError("noise target grouping")
            for a in range(0,len(qs),w):
                chunk=qs[a:a+w]
                allowed=(_PAULI,)*w if name.startswith("DEPOLARIZE") else ((name[0],),)
                for pp in product(*allowed):
                    if all(p=="I" for p in pp):continue
                    v=0
                    for q,p in zip(chunk,pp):v^=response(q,p)
                    emit(i,a,a+w,chunk,"".join(pp),v)
                if name.startswith("DEPOLARIZE"):
                    for q in chunk:
                        for p in ("X","Z"):coordinate(i,a,a+w,q,p,response(q,p))
                else:coordinate(i,a,a+w,chunk[0],name[0],response(chunk[0],name[0]))
            continue
        if name in ("E","CORRELATED_ERROR","ELSE_CORRELATED_ERROR"):
            if not args or args[0]<=0:continue
            pp=[]
            for t in ts:
                p="X" if t.is_x_target else "Y" if t.is_y_target else "Z" if t.is_z_target else None
                if p is None:raise ValueError("correlated non-Pauli target")
                pp.append(p)
            v=0
            for q,p in zip(qs,pp):v^=response(q,p)
            emit(i,0,len(qs),qs,"".join(pp),v,(group[i],0,len(qs)))
            continue
        if name in measures:
            mc-=len(qs)
            if mc<0:raise ValueError("measurement reverse count")
            m=name[-1] if name[-1] in "XYZ" else "Z"
            for j,q in enumerate(qs):
                if not name.startswith("MR") and (x[q] or z[q]):
                    raise ValueError("live nonreset measurement unsupported")
                v=rec[mc+j]
                if args and args[0]>0:emit(i,j,j+1,[q],"M",v);coordinate(i,j,j+1,q,"M",v)
                # Reset/discard kills the prior Pauli frame except for the
                # anti-commuting component flipping the reported outcome.
                x[q]=v if m in "ZY" else 0;z[q]=v if m in "XY" else 0
            continue
        if name in ("R","RX","RY"):
            for q in qs:x[q]=z[q]=0
            continue
        if name in ("CX","CNOT","CY","CZ","SWAP"):
            if len(qs)%2 or any(not t.is_qubit_target for t in ts):raise ValueError("controlled/classical gate")
            for c,t in reversed(list(zip(qs[::2],qs[1::2]))):
                if name in ("CX","CNOT"):x[c]^=x[t];z[t]^=z[c]
                elif name=="CZ":x[c]^=z[t];x[t]^=z[c]
                elif name=="SWAP":x[c],x[t]=x[t],x[c];z[c],z[t]=z[t],z[c]
                elif name=="CY": # CY = (I S) CX (I S^dagger)
                    x[t]^=z[t];x[c]^=x[t];z[t]^=z[c];x[t]^=z[t]
            continue
        if name in ("H","H_XZ","S","S_DAG","SQRT_Z","SQRT_Z_DAG","SQRT_X","SQRT_X_DAG","X","Y","Z","I"):
            for q in qs:
                if name in ("H","H_XZ"):x[q],z[q]=z[q],x[q]
                elif name in ("S","S_DAG","SQRT_Z","SQRT_Z_DAG"):x[q]^=z[q]
                elif name in ("SQRT_X","SQRT_X_DAG"):z[q]^=x[q]
            continue
        raise ValueError("unsupported operation: "+name)
    return tuple(reversed(cols)),tuple(reversed(basis))

def signature_locations(columns):
    out={}
    for c in columns:
        if c.detector or c.logical:
            out.setdefault((c.detector,c.logical),set()).add(c.location)
    return out

def gf2_rank(values):
    piv={}
    for v in values:
        while v:
            p=v.bit_length()-1
            if p not in piv:piv[p]=v;break
            v^=piv[p]
    return len(piv)

def audit(columns):
    """All <=2-signature joins; compatible <=4-location witnesses if found."""
    where=signature_locations(columns);keys=sorted(where);seen={0:(0,())};conflicts=0;bad=None
    def add(d,l,path):
        nonlocal conflicts,bad
        old=seen.get(d)
        if old is None:seen[d]=(l,path);return
        if old[0]==l:return
        conflicts+=1;ids=tuple(sorted(set(old[1])^set(path)))
        if not ids or bad is not None and len(ids)>=bad["weight"]:return
        for places in product(*(sorted(where[keys[j]]) for j in ids)):
            if len(set(places))!=len(places):continue
            v=w=0
            for j in ids:v^=keys[j][0];w^=keys[j][1]
            if v or not w:raise ArithmeticError("collision replay")
            bad={"weight":len(ids),"logical":w,"signatures":[keys[j] for j in ids],"locations":places}
            break
    for j,(d,l) in enumerate(keys):add(d,l,(j,))
    pairs=0
    for i,(d,l) in enumerate(keys):
        for j in range(i+1,len(keys)):
            d2,l2=keys[j];add(d^d2,l^l2,(i,j));pairs+=1
    return {"lower":5 if not conflicts else None,"upper":None if bad is None else bad["weight"],
        "conflicts":conflicts,"witness":bad,"unique_signatures":len(keys),"pairs":pairs}
