"""Matched final-stage data-CNOT fault stress with/without hook flags."""
from pathlib import Path
import json,sys
from collections import Counter,defaultdict
from random import Random
from benchmark_confirmed_qec_r12 import Run
from axiom_gtc.streamed_information_qec import quotient

def match_groups(s,n):
    anc={};keys={}
    for op in reversed(s.s._ops):
        if op.kind=='readout':anc[op.wires[0]]=op.obs
        elif op.kind=='prep':anc.pop(op.wires[0],None)
        elif op.kind=='cnot' and min(op.wires)<n:keys[op.location]=(anc[max(op.wires)],min(op.wires))
    groups=defaultdict(list)
    for e in s.events:
        if e.location in keys:groups[keys[e.location]].append(e)
    return [sorted(g,key=lambda e:e.pauli) for _,g in sorted(groups.items())]

def main(root,name):
    run=Run(name);m=run.m;m.decoder.policy='always';s=run.sampler('ZX',True)
    groups=match_groups(s,run.code.n);assert len(groups)==703
    results=[]
    for seed in (629921,629922):
        rng=Random(seed);cnt=Counter()
        for i in range(768):
            e=rng.choice(run.eligible);h=e.history;a=m.actions[h];q=m.probes[a].observe(e.joint)
            f=rng.choice(rng.choice(groups));r=m.confirmations['ZX'].observe(e.joint)^f.history
            x=e.x^f.x;z=e.z^f.z;rx,rz,k=m.decoder.correction(h,q,r,'ZX')
            j=quotient(run.code,x^rx,z^rz);cnt['strict_failures']+=j!=0;cnt['outside_radius1']+=j not in run.r1;cnt['unknown']+=not k
            cnt['flag_detected']+=r>>52!=0
            if i<32:
                v=m.execute(base_faults={e.location:e.pauli},potential_confirmation_faults={'ZX':{f.location:f.pauli}})
                assert(v.history,v.probe_history,v.confirmation_history,v.x,v.z,v.correction_x,v.correction_z)==(h,q,r,x,z,rx,rz)
                cnt['direct_replays']+=1
        results.append({'seed':seed,'trials':768,**cnt});print(name,results[-1],flush=True)
    Path(root,name+'-last-stage.json').write_text(json.dumps({'schema':'axiom.r12.last-stage-flags/v1','arm':name,'results':results,
        'actual_confirmation_ticks':len(s.s.ticks),'confirmation_counts':s.s.counts,
        'semantics':'uniform matched check/data CNOT and Pauli alternatives; forced base plus final confirmation CNOT fault, clean first probe, noiseless recovery; no terminal oracle'},indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
