"""Recheck selected 12-wire rolling circuits on an independent dense input."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from qiskit.quantum_info import Statevector
from benchmark_joint_observable_r22 import family,targets,Case
from benchmark_rolling_frame_r25 import rolling_candidate,verify
ROOT=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--replay",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    f=json.load(open(a.replay));rows=[]
    for old in f["cases"]:
        if old["input_wires"]!=12:continue
        n=12;q=family(old["family"],n,old["seed"]);case=Case(q,targets(n,old["seed"]),old["seed"])
        rng=np.random.default_rng(old["seed"]+88719);v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v)
        case.init=Statevector(v);case.reference_random=case.init.evolve(q);case.ref_cache.clear()
        selected=set()
        for i,s in enumerate(old["single"]):
            for m in ("cx","depth"):
                route=s[m]["chosen"]["route"]
                if route.startswith("rolling_"):selected.add(((i,),route))
        for j in old["joint"].values():
            for g,r in zip(j["exact_R25"]["groups"],j["exact_R25"]["routes"]):
                if r.startswith("rolling_"):selected.add((tuple(g),r))
        receipts=[]
        for group,route in sorted(selected):
            _,cut,mode,look=route.split("_");cand=rolling_candidate(case,group,int(cut),mode,int(look));assert cand is not None
            receipt=verify(case,group,route,*cand);receipts.append(receipt)
        rows.append({"family":old["family"],"wires":n,"new_coherent_seed":old["seed"]+88719,"receipts":receipts})
        print(old["family"],len(receipts),max((r["max_error"] for r in receipts),default=0),flush=True)
    a.out.write_text(json.dumps({"scope":"selected rolling routes, frozen native compiler configuration, independent coherent input plus zero input","rows":rows},separators=(",",":"),allow_nan=False)+"\n")
