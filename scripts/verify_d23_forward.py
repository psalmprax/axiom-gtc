"""Direct forward deterministic fault injection against packed H/L columns."""
import argparse,json,hashlib
from pathlib import Path
from random import Random
import numpy as np
from axiom_gtc.d23_symplectic_fault_matrix import construct
from axiom_gtc.r39_physical_memory import export_r39_memory
from benchmark_d23_symplectic import schedule,ARMS
from benchmark_r39_noise import PROFILES

def replay(circuit,col):
    import stim
    out=stim.Circuit()
    noise={"DEPOLARIZE1","DEPOLARIZE2","X_ERROR","Y_ERROR","Z_ERROR","E","CORRELATED_ERROR","ELSE_CORRELATED_ERROR"}
    measures={"M","MX","MY","MR","MRX","MRY"}
    for i,op in enumerate(circuit.flattened()):
        selected=i==col.instruction
        if op.name in noise:
            if selected:
                for q,p in zip(col.qubits,col.paulis):
                    if p!="I":out.append(p+"_ERROR",[q],1.)
        elif op.name in measures:
            if selected:
                if col.paulis!="M":raise ValueError("readout fault")
                for j,t in enumerate(op.targets_copy()):out.append(op.name,[t],1. if col.start<=j<col.end else 0.)
            else:out.append(op.name,op.targets_copy())
        else:
            if selected:raise ValueError("selected nonnoise operation")
            out.append(op)
    d,l=out.compile_detector_sampler(seed=451991).sample(4,separate_observables=True)
    mask=lambda v:int.from_bytes(np.packbits(v,bitorder="little").tobytes(),"little")
    if any((mask(x),mask(y))!=(col.detector,col.logical) for x,y in zip(d,l)):
        raise ArithmeticError("independent deterministic replay mismatch")
    return {"instruction":col.instruction,"location":col.location,"qubits":col.qubits,"paulis":col.paulis,
        "d":col.detector,"l":col.logical,"shots":4,"sha256":hashlib.sha256(str(out).encode()).hexdigest()}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for ai,arm in enumerate(ARMS):
        s=schedule(arm)
        for rounds in (1,3):
            for pi,p in enumerate(PROFILES):
                for axis_i,axis in enumerate(("X","Z")):
                    obj,_=export_r39_memory(s,axis,rounds,p);c=obj.circuit;cols,_=construct(c);ops=list(c.flattened())
                    by={}
                    for f in cols:by.setdefault(ops[f.instruction].name,[]).append(f)
                    rng=Random(451000+100*ai+10*rounds+2*pi+axis_i)
                    checks=[replay(c,rng.choice(items)) for name,items in sorted(by.items())]
                    rows.append({"arm":arm,"rounds":rounds,"profile_index":pi,"axis":axis,"checks":checks})
                    print(arm,rounds,pi,axis,len(checks),flush=True)
    a.out.write_text(json.dumps({"rows":rows,"alternatives":sum(len(r["checks"]) for r in rows),"shots":4*sum(len(r["checks"]) for r in rows)},indent=2)+"\n")
if __name__=="__main__":main()
