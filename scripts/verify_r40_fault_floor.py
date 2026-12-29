"""Independent vectorized pair-sort collision check for chosen R40 geometry."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from audit_r38_steady_distance import census
from benchmark_r39_noise import PROFILES
from axiom_gtc.r39_physical_memory import export_r39_memory
from search_r40_subset_geometry import expanded_correlation
from benchmark_r40_codesign import arm_schedule

def pair_sort(circuit):
    where=census(circuit);keys=sorted(where);n=len(keys)
    if circuit.num_detectors>128:raise ValueError("two-limb cap")
    ds=np.array([d&((1<<64)-1) for d,l in keys],dtype=np.uint64)
    hi=np.array([d>>64 for d,l in keys],dtype=np.uint64)
    ls=np.array([l for d,l in keys],dtype=np.uint16)
    i,j=np.triu_indices(n,k=1)
    lo=np.concatenate((np.array([0],np.uint64),ds,ds[i]^ds[j]))
    high=np.concatenate((np.array([0],np.uint64),hi,hi[i]^hi[j]))
    lg=np.concatenate((np.array([0],np.uint16),ls,ls[i]^ls[j]))
    order=np.lexsort((lo,high));lo=lo[order];high=high[order];lg=lg[order]
    equal=(lo[1:]==lo[:-1])&(high[1:]==high[:-1]);bad=equal&(lg[1:]!=lg[:-1])
    return {"signatures":n,"pairs":len(i),"zero_and_singles_and_pairs":len(lo),
        "adjacent_conflicts":int(bad.sum()),"lower":5 if not bad.any() else None}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    base=json.loads((a.out/"layout-short-0.json").read_text())
    s=arm_schedule("R40-116-layout0",a.out);rows=[]
    for pi,p in enumerate(PROFILES):
        for axis in ("X","Z"):
            obj,_=export_r39_memory(s,axis,3,p);c=obj.circuit;x=expanded_correlation(c) if pi else c
            t=time.monotonic();r=pair_sort(x);prior=base["audits" if pi else "uniform_audit"][axis]
            assert r["lower"]==prior["lower"]==5 and r["pairs"]==prior["pair_count"]
            rows.append({"profile":pi,"axis":axis,"circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),**r,"seconds":time.monotonic()-t})
            print(pi,axis,r,flush=True)
    (a.out/"independent-pair-sort.json").write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
