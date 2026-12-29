"""Independently replay actual four-location correlated-noise control witnesses."""
import argparse,json,re,hashlib
from pathlib import Path
import numpy as np
from benchmark_r38_codesign import physical
from benchmark_r39_noise import PROFILES
from axiom_gtc.r39_physical_memory import export_r39_memory
from search_r40_subset_geometry import expanded_correlation
from search_r40_layout import grouped_locations
from audit_r38_steady_distance import audit

def replay(original,expanded,witness):
    import stim
    groups=grouped_locations(original,expanded,witness)
    if groups is None:raise ValueError("incompatible categorical locations")
    chosen={i:(u,v,s) for (i,u,v),s in zip(witness["locations"],witness["physical_alternatives"])}
    if len(chosen)!=len(witness["locations"]):raise ValueError("multiple target ranges in one instruction not supported")
    out=stim.Circuit()
    noise={"DEPOLARIZE1","DEPOLARIZE2","X_ERROR","Y_ERROR","Z_ERROR","E","CORRELATED_ERROR","ELSE_CORRELATED_ERROR"}
    measures={"M","MX","MY","MR","MRX","MRY"}
    for i,ins in enumerate(original.flattened()):
        selected=chosen.get(i)
        if ins.name in noise:
            if selected:
                u,v,s=selected
                m=re.search(r"flipped_pauli_product: ([^\n]+)",s)
                if not m:raise ValueError("missing Pauli alternative")
                for pauli,q in re.findall(r"([XYZ])(\d+)",m.group(1)):
                    out.append(pauli+"_ERROR",[int(q)],1.)
        elif ins.name in measures:
            if selected:
                u,v,s=selected
                if "flipped_measurement" not in s:raise ValueError("unsupported measurement witness")
                for j,t in enumerate(ins.targets_copy()):out.append(ins.name,[t],1. if u<=j<v else 0.)
            else:out.append(ins.name,ins.targets_copy())
        else:
            if selected:raise ValueError("unsupported fault gate")
            out.append(ins)
    d,l=out.compile_detector_sampler(seed=401991).sample(16,separate_observables=True)
    mask=int.from_bytes(np.packbits(l[0],bitorder="little").tobytes(),"little")
    if d.any() or mask!=witness["logical_mask"] or not np.all(l==l[0]):
        raise ArithmeticError("physical witness replay failed")
    return {"actual_location_groups":groups,"all_detectors_zero":True,"logical_mask":mask,
        "replay_shots":16,"deterministic_circuit_sha256":hashlib.sha256(str(out).encode()).hexdigest()}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for arm in ("R38-cross2-60checks-fused","R38-BB72-fused"):
        s,_,_=physical(arm)
        for i,p in enumerate(PROFILES):
            for axis in ("X","Z"):
                obj,stats=export_r39_memory(s,axis,3,p);c=obj.circuit
                x=expanded_correlation(c) if i else c;r=audit(x)
                row={"arm":arm,"profile":i,"axis":axis,"stats":stats,**r}
                if i and r["witness"] is not None:
                    row["actual_replay"]=replay(c,x,r["witness"])
                rows.append(row);print(arm,i,axis,r["lower"],r["upper"],row.get("actual_replay"),flush=True)
    a.out.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
