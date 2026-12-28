"""Fresh finite-geometry selection with fixed adaptive decoder.

Eight frozen valid crossing-order candidates; development selects by total
held-out-independent block errors on matched shot budgets. New independent
validation is separate. No general code-distance or hardware claim.
"""
import argparse,json,time,collections
from pathlib import Path
import numpy as np
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.adaptive_detector_portfolio import AdaptiveDetectorPortfolio
from benchmark_correlated_detector_r18 import setup_arm
from benchmark_independent_qec import integers
from benchmark_tesseract_reference import interval
def one(arm,axis,rate,shots,seed,policy):
    s,r=setup_arm(arm,0);p={k:rate for k in ("cnot","prep","idle","readout")};p["correlated_idle"]=0.
    j=export_stim_memory(s,axis,3,p);sp=export_stim_memory(s,axis,3,p,joint=False)
    d,truth=j.circuit.compile_detector_sampler(seed=seed).sample(shots,separate_observables=True);sd=d[:,split_projection(j,sp)]
    start=time.perf_counter();dec=AdaptiveDetectorPortfolio(s,r,axis,3,p,policy=policy,events=event_signatures(s));setup=time.perf_counter()-start;start=time.perf_counter()
    fail=invalid=0
    for ds,jd,t in zip(integers(sd),integers(d),integers(truth)):
        v,valid,_=dec.decode(ds,jd);fail+=not valid or v!=t;invalid+=not valid
    return {"arm":arm,"axis":axis,"rate":rate,"shots":shots,"seed":seed,"policy":policy,"resources":{"data":s.n,"logical":s.code.k,"wires":s.max_wire,"cnot":s.counts["cnot"],"ticks":len(s.ticks)},"failures":fail,"invalid":invalid,"wilson95":interval(fail,shots),"setup_seconds":setup,"decode_seconds":time.perf_counter()-start,"stats":dict(dec.stats)}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",required=True);p.add_argument("--rate",type=float,default=.005);p.add_argument("--shots",type=int,default=100);p.add_argument("--seed",type=int,default=315901);p.add_argument("--policy",default="accurate");p.add_argument("--holdout",action="store_true");a=p.parse_args()
    rows=[]
    for i,axis in enumerate(("X","Z")):
        row=one(a.arm,axis,a.rate,a.shots,a.seed+i,a.policy);rows.append(row);print(row,flush=True)
        a.out.write_text(json.dumps({"scope":"independent finalist holdout" if a.holdout else "finite-schedule screening; selection only on development budget","rows":rows},indent=2)+"\n")
