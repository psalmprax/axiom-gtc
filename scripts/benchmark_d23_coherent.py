"""Exact representative local CPTP controls, no sampling or Pauli approximation."""
import argparse,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.d23_coherent_control import code,metrics,ideal_terminal,observed_cycle,local_channel,channel,knill_laflamme
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    stab,v,corr,psi=code();r0=np.outer(psi,psi.conj());rows=[];single=[]
    kl=knill_laflamme(v)
    for kind in ("coherent","damping","depolarizing"):
        for q in range(5):
            r=channel(r0,local_channel(kind,.02),(q,),6);m=metrics(ideal_terminal(r,stab,corr),psi)
            single.append({"kind":kind,"qubit":q,**m})
    for p in (.005,.02):
        for kind in ("off","coherent","coherent_twirl","damping","damping_twirl","depolarizing"):
            start=time.monotonic();r=observed_cycle(r0,kind,p,corr);m=metrics(ideal_terminal(r,stab,corr),psi)
            row={"kind":kind,"p":p,"cycles":1,"after_ideal_terminal":m,"seconds":time.monotonic()-start}
            rows.append(row);print(kind,p,m["entanglement_infidelity"],m["bell_choi_trace_distance"],flush=True)
            a.out.write_text(json.dumps({"scope":"representative five-qubit code, exact density; noisy sequential controlled Pauli extraction, local target/control/prep/readout/recovery channels; no idle noise; one cycle then ideal terminal; not threshold","knill_laflamme":kl,"single_location_controls":single,"rows":rows},indent=2)+"\n")
if __name__=="__main__":main()
