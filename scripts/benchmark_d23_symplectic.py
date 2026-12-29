"""Independent H/L matrix vs Stim single-event census and physical fault floor."""
import argparse,json,hashlib,time,re
from pathlib import Path
import numpy as np
from axiom_gtc.d23_symplectic_fault_matrix import construct,signature_locations,audit,gf2_rank
from axiom_gtc.r39_physical_memory import export_r39_memory
from benchmark_r39_noise import PROFILES
from benchmark_r38_codesign import physical
from benchmark_r40_codesign import arm_schedule
from search_r40_subset_geometry import expanded_correlation
from audit_r38_steady_distance import census
from benchmark_correlated_detector_r18 import setup_arm

ARMS=("R40-116-layout0","R38-cross2-60checks-fused","R38-BB72-fused")
def schedule(arm):
    if arm==ARMS[0]:
        p=Path(__file__).resolve().parents[1]/"docs/evidence/axiom-r40-codesign"
        return arm_schedule(arm,p)
    return physical(arm)[0]
def groupmap(c):
    out={};start=None
    for i,o in enumerate(c.flattened()):
        if o.name in ("E","CORRELATED_ERROR"):start=i;out[i]=i
        elif o.name=="ELSE_CORRELATED_ERROR":out[i]=start
        else:start=None;out[i]=i
    return out
def save_columns(path,cols,basis,nd):
    # Compact exact packed bit-column matrices, grouped physical locations;
    # data width bound for two-limb detector representation.
    if nd>256:raise ValueError("matrix width")
    def arr(cs):
        return np.array([[(v.detector>>(64*j))&((1<<64)-1) for j in range((nd+63)//64)] for v in cs],dtype=np.uint64)
    def location(cs):return np.array([v.location for v in cs],dtype=np.int32)
    np.savez_compressed(path,H=arr(cols),L=np.array([v.logical for v in cols],dtype=np.uint16),
        location=location(cols),instruction=np.array([v.instruction for v in cols],dtype=np.int32),
        basis_H=arr(basis),basis_L=np.array([v.logical for v in basis],dtype=np.uint16),basis_location=location(basis),
        basis_qubit=np.array([v.qubits[0] for v in basis],dtype=np.int16),basis_pauli=np.array([v.paulis.encode() for v in basis],dtype="S1"))
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();rows=[]
    for arm_i,arm in enumerate(ARMS):
        s=schedule(arm)
        for rounds in (1,3):
            for pi,p in enumerate(PROFILES):
                for axis in ("X","Z"):
                    obj,stats=export_r39_memory(s,axis,rounds,p);c=obj.circuit
                    t=time.monotonic();cols,base=construct(c);ours=signature_locations(cols)
                    exp=expanded_correlation(c) if pi else c;gm=groupmap(c)
                    ext=census(exp);want={k:{(gm[i],u,v) for i,u,v in places} for k,places in ext.items()}
                    if ours!=want:
                        extra=set(ours)-set(want);missing=set(want)-set(ours)
                        mismatch=sum(ours[k]!=want[k] for k in set(ours)&set(want))
                        raise ArithmeticError(f"signature-location mismatch {len(extra)} {len(missing)} {mismatch}")
                    r=audit(cols);nd=c.num_detectors
                    f=a.out/f"matrix-{arm_i}-{rounds}-{pi}-{axis}.npz";save_columns(f,cols,base,nd)
                    row={"arm":arm,"rounds":rounds,"profile_index":pi,"axis":axis,"resources":stats,
                        "nd":nd,"nl":c.num_observables,"physical_alternatives":len(cols),"coordinate_columns":len(base),
                        "rank_H":gf2_rank(v.detector for v in cols),"rank_HL":gf2_rank(v.detector|(v.logical<<nd) for v in cols),
                        "signature_location_pairs":sum(len(v) for v in ours.values()),"stim_exact_match":True,
                        "fault_audit":r,"matrix_file":f.name,"matrix_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),
                        "circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),"seconds":time.monotonic()-t}
                    rows.append(row);(a.out/"symplectic-summary.json").write_text(json.dumps(rows,indent=2)+"\n")
                    print(arm,rounds,pi,axis,len(cols),r["lower"],r["upper"],r["conflicts"],flush=True)
if __name__=="__main__":main()
