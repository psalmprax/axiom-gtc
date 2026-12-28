"""Cross-check literal Stim circuit against native single-location signatures."""
import argparse,json,random
from pathlib import Path
import numpy as np
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection
from axiom_gtc.correlated_detector_qec import detector_view
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_correlated_detector_r18 import setup_arm
ZERO={k:0. for k in ("cnot","prep","readout","idle","correlated_idle")}
def integer(row):return int.from_bytes(np.packbits(row,bitorder="little").tobytes(),"little")
def audit(arm,seed,rounds,count):
    s,r=setup_arm(arm,seed);events=event_signatures(s)
    rng=random.Random(1729+seed);out=[]
    for axis in ("X","Z"):
        view=detector_view(s,r,axis,rounds,joint=True)
        a=export_stim_memory(s,axis,rounds,ZERO);b=export_stim_memory(s,axis,rounds,ZERO,joint=False)
        projection=split_projection(a,b)
        assert a.boundary_slots==view.positions and a.circuit.num_detectors==view.width
        # Independently implemented zero-noise circuit must be deterministic.
        d,l=a.circuit.compile_detector_sampler(seed=11).sample(16,separate_observables=True)
        assert not d.any() and not l.any()
        assert a.circuit.detector_error_model().num_observables==s.code.k
        picked=[]
        for kind in sorted({e.kind for e in events}):
            pool=[e for e in events if e.kind==kind]
            picked.extend(rng.sample(pool,min(count,len(pool))))
        checks=0
        for e in picked:
            t=rng.randrange(rounds)
            stim=export_stim_memory(s,axis,rounds,ZERO,fault_override=(t,e.location,e.pauli))
            d,l=stim.circuit.compile_detector_sampler(seed=13).sample(1,separate_observables=True)
            actual=integer(d[0]),integer(l[0]);expected=view.error_column(e.history,e.joint,t)
            assert actual==expected,(arm,axis,t,e,actual,expected)
            checks+=1
        for q in range(s.n):
            stim=export_stim_memory(s,axis,rounds,ZERO,final_fault=q)
            d,l=stim.circuit.compile_detector_sampler(seed=17).sample(1,separate_observables=True)
            assert (integer(d[0]),integer(l[0]))==view.readout_column(q),(arm,axis,q)
            checks+=1
        out.append({"axis":axis,"checks":checks,"independent_physical_location_checks":len(picked),"all_final_readout_fault_checks":s.n,"zero_noise_shots":16,"joint_detectors":a.circuit.num_detectors,"split_detectors":b.circuit.num_detectors})
        print(arm,axis,checks,flush=True)
    return {"arm":arm,"schedule_seed":seed,"rounds":rounds,"data":s.n,"logical":s.code.k,"results":out}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--count",type=int,default=5);a=p.parse_args()
    rows=[]
    for arm in ("parallel-shear8-64-full-cross2","parallel-shear8-64-full","bb72-native"):
        rows.append(audit(arm,0,3,a.count));a.out.write_text(json.dumps({"scope":"deterministic independent Stim faults versus native signatures","rows":rows},indent=2)+"\n")
