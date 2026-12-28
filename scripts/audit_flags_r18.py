"""Exact single-fault raw hook containment conditioned on actual flag bits."""
import json
from pathlib import Path
from axiom_gtc.external_bicycle_qec import translation_parallel_extraction
from axiom_gtc.selective_fault_flags import flagged_parallel_base,shared_flag_parallel_base
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.streamed_information_qec import quotient
from collections import Counter
from random import Random

def main():
    out={}
    for rec in ('shear8','shearalt3'):
        b,r,_=translation_parallel_extraction(rec,ancillas=52,seed=1)
        for label in ('none','flags12','flags28','shared2','shared3'):
            if label=='none':s=b;cert={}
            elif label.startswith('flags'):s,_,cert=flagged_parallel_base(b,r,int(label[5:]))
            else:s,_,cert=shared_flag_parallel_base(b,r,int(label[6:]))
            c=s.code;r1={0}
            for q in range(c.n):
                for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:r1.add(quotient(c,x,z))
            cnt=Counter();es=event_signatures(s)
            for e in es:
                if e.kind=='correlated_idle':continue
                flag=bool(e.history>>b.obs_limit);hook=e.joint not in r1
                cnt['ordinary']+=1;cnt['outside_r1']+=hook;cnt['outside_r1_flagged']+=hook and flag;cnt['outside_r1_unflagged']+=hook and not flag
                cnt['flagged']+=flag
            for e in Random(21801).sample(es,128):
                v=s.execute(faults={e.location:e.pauli});assert(v.history,v.x,v.z)==(e.history,e.x,e.z)
            out[rec+'-'+label]={'counts':dict(cnt),'wires':s.max_wire,'ticks':len(s.ticks),'cnot':s.counts['cnot'],'certificate':cert}
            print(rec,label,dict(cnt),flush=True)
    (Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/flag-audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
