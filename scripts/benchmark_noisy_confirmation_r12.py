"""Fresh matched data-gate pairs with actual full confirmation/recovery noise.

The location and Pauli alternatives of the first probe are identical across
the plain arms. Additional noisy confirmation is executed only if selected.
"""
from pathlib import Path
import json,sys
from collections import Counter
from random import Random
from benchmark_confirmed_qec_r12 import Run,HOLD,RECOVERY
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.information_css_schedule import event_signatures

def main(root,name):
    run=Run(name);m=run.m;out={'schema':'axiom.r12.noisy-confirmation-stress/v1','arm':name,'panels':[]}
    for i,p in enumerate([HOLD[0],HOLD[2],{k:v*10 for k,v in HOLD[2].items()}]):
        rate=RECOVERY[0] if i==0 else RECOVERY[2] if i==1 else 0.005
        rng=Random(882001+i);cnt=Counter()
        for shot in range(1536):
            e=rng.choice(run.eligible);h=e.history;a=m.actions[h];pr=m.probes[a]
            f=rng.choice(rng.choice(run.data_interactions(a)));q=pr.observe(e.joint)^f.history
            x=e.x^f.x;z=e.z^f.z;b=m.decoder.confirmation(h,q);r=0;cf={}
            # Same independent potential confirmation and recovery streams across arms.
            confirm_rng=Random(rng.getrandbits(64));recovery_rng=Random(rng.getrandbits(64))
            if b!='none':
                cr=m.confirmations[b];rh,dx,dz,cf=run.sampler(b,True).draw(confirm_rng,p,True)
                r=cr.observe(quotient(run.code,x,z))^rh;x^=dx;z^=dz
                cnt['confirmed']+=1;cnt['confirmation_faults']+=len(cf);cnt['confirmation_fault_trials']+=bool(cf)
                cnt['confirm_cnots']+=cr.schedule.counts['cnot'];cnt['confirm_ticks']+=len(cr.schedule.ticks)
            rx,rz,known=m.decoder.correction(h,q,r,b)
            if shot<32:
                o=m.execute(base_faults={e.location:e.pauli},potential_probe_faults={a:{f.location:f.pauli}},
                            potential_confirmation_faults={b:cf})
                assert(o.history,o.probe_history,o.confirmation,o.confirmation_history,o.x,o.z,o.correction_x,o.correction_z)==(h,q,b,r,x,z,rx,rz)
                cnt['physical_checks']+=1
            x^=rx;z^=rz
            for site in range(run.code.n):
                if recovery_rng.random()<rate:
                    xx,zz=recovery_rng.choice(((1,0),(0,1),(1,1)))
                    if (rx|rz)>>site&1:x^=xx<<site;z^=zz<<site;cnt['recovery_faults']+=1
            v=quotient(run.code,x,z);cnt['strict_failures']+=v!=0;cnt['outside_radius1']+=v not in run.r1;cnt['unknown']+=not known
        row={'seed':882001+i,'trials':1536,'profile':p,'recovery_rate':rate,'metrics':dict(cnt)}
        out['panels'].append(row);print(name,row,flush=True)
        Path(root,name+'-noisy-stress.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
