"""Fresh repeated-cycle and forced late-fault trials on identical R12 circuits."""
from pathlib import Path
from collections import Counter
import json,argparse,time
from random import Random
from axiom_gtc.spacetime_information_qec import *
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.noisy_css_trajectory import logical_probe_state,_physical_pauli
from axiom_gtc.multi_css_sector import MultiCSSSector
from benchmark_confirmed_qec_r12 import Run,HOLD,RECOVERY

ARMS={'r12':None,'static128':(128,'static'),'state128':(128,'stateful'),'state512':(512,'stateful'),'state128_probe':(128,'stateful'),'reservoir128':(128,'stateful')}

class SpacetimeRun(Run):
    def __init__(self,name):
        super().__init__('plain_adaptive');self.name=name
        settings=ARMS[name];self.filter=None if settings is None else (BeliefDirectedDecoder if name=='state128_probe' else SyndromeReservoirDecoder if name=='reservoir128' else SpacetimeDecoder)(self.m,beam=settings[0],mode=settings[1])
    def reset(self):
        if self.filter is not None:self.filter.reset()
    def correct(self,h,q,r,a,b):
        if self.filter is None:
            rx,rz,known=self.m.decoder.correction(h,q,r,b);return rx,rz,known
        k=self.filter.correction(h,q,r,a,b);return k.correction_x,k.correction_z,k.known
    def execute(self,initial,p,rate,seed,verify=False):
        m=self.m;ix,iz=initial;rng=Random(seed)
        draw_base=Random(rng.getrandbits(64));draw_probe=Random(rng.getrandbits(64));draw_confirm=Random(rng.getrandbits(64));recseed=rng.getrandbits(64)
        bh,dx,dz,bf=self.base.draw(draw_base,p,verify)
        j=quotient(self.code,ix,iz);h=bh^(j&((1<<52)-1));x=ix^dx;z=iz^dz
        a=m.actions.get(h,'none') if self.filter is None else self.filter.probe_action(h);q=r=0;ff={};cf={};ticks=len(m.base.ticks);cnots=m.base.counts['cnot'];reads=m.base.counts['readout']
        if a!='none':
            pr=m.probes[a];fh,dx,dz,ff=self.sampler(a).draw(draw_probe,p,verify)
            q=fh^pr.observe(quotient(self.code,x,z));x^=dx;z^=dz;ticks+=len(pr.schedule.ticks);cnots+=pr.schedule.counts['cnot'];reads+=pr.schedule.counts['readout']
        b=m.decoder.confirmation(h,q) if self.filter is None else self.filter.confirmation_action(h,q,a)
        if b!='none':
            cr=m.confirmations[b];rh,dx,dz,cf=self.sampler(b,True).draw(draw_confirm,p,verify)
            r=rh^cr.observe(quotient(self.code,x,z));x^=dx;z^=dz;ticks+=len(cr.schedule.ticks);cnots+=cr.schedule.counts['cnot'];reads+=cr.schedule.counts['readout']
        rx,rz,known=self.correct(h,q,r,a,b)
        if verify:
            o=m.base.execute(ix,iz,bf);assert o.history==h
            if a!='none':
                o=m.probes[a].schedule.execute(o.x,o.z,ff);assert o.history==q
            if b!='none':
                o=m.confirmations[b].schedule.execute(o.x,o.z,cf);assert o.history==r
            assert(o.x,o.z)==(x,z)
        x^=rx;z^=rz
        if rx or rz:
            rr=Random(recseed)
            for site in range(self.code.n):
                if rr.random()<rate:
                    xx,zz=rr.choice(((1,0),(0,1),(1,1)))
                    if (rx|rz)>>site&1:x^=xx<<site;z^=zz<<site
        return (x,z),ticks,cnots,reads,(rx|rz).bit_count(),known,a,b

    def forced_late_cycles(self,seed,n,profile_index=None):
        rng=Random(seed);cnt=Counter();m=self.m
        for i in range(n):
            self.reset()
            # Exactly one base fault and one actual final confirmation
            # fault. First probe clean. Follow-up cycles physically run.
            e=rng.choice(self.eligible);h=e.history;a=m.actions[h];q=m.probes[a].observe(e.joint);b=m.decoder.confirmation(h,q)
            if b=='none':cnt['not_confirmed']+=1;continue
            f=rng.choice(rng.choice(self.sampler(b,True).locations));r=m.confirmations[b].observe(e.joint)^f.history
            x=e.x^f.x;z=e.z^f.z;rx,rz,k=self.correct(h,q,r,a,b);v=(x^rx,z^rz)
            j=quotient(self.code,*v);cnt['executed']+=1;cnt['initial_failures']+=j!=0;cnt['initial_outside_radius1']+=j not in self.r1
            if i<32:
                direct=m.execute(base_faults={e.location:e.pauli},potential_confirmation_faults={b:{f.location:f.pauli}})
                assert(direct.history,direct.probe_history,direct.confirmation_history,direct.x,direct.z)==(h,q,r,x,z)
                cnt['direct_initial_replays']+=1
            p={key:0. for key in m.base.counts} if profile_index is None else HOLD[profile_index]
            rate=0. if profile_index is None else RECOVERY[profile_index]
            for t in (1,2):
                v,ticks,g,reads,recovery,known,action,confirm=self.execute(v,p,rate,rng.getrandbits(64),verify=i<32)
                j=quotient(self.code,*v);cnt[f'after{t}_failures']+=j!=0;cnt[f'after{t}_outside_radius1']+=j not in self.r1
                cnt[f'after{t}_cnot']+=g;cnt[f'after{t}_recovery_gates']+=recovery
                if self.code.syndrome(*v)==(0,0):cnt[f'after{t}_logical_failure']+=self.code.logical_masks(*v)!=(0,0)
        return {'seed':seed,'attempted':n,'subsequent_noise_profile':profile_index,**cnt}

    def stochastic_spacetime(self,j,cycles,n,seed_offset=0):
        p=HOLD[j];rate=RECOVERY[j];seed=3012800+j*100+cycles+seed_offset;master=Random(seed);cnt=Counter();actions=Counter();conf=Counter()
        for shot in range(n):
            initial=(0,0);self.reset()
            for cy in range(cycles):
                v,t,g,reads,r,known,a,b=self.execute(initial,p,rate,master.getrandbits(64),verify=shot<16)
                initial=v;cnt.update(ticks=t,cnot=g,readouts=reads,recovery_gates=r,unknown=int(not known))
                actions[a]+=1;conf[b]+=1;joint=quotient(self.code,*v);cnt['cycle_failures']+=joint!=0
            joint=quotient(self.code,*initial);cnt['final_failures']+=joint!=0;cnt['outside_radius1']+=joint not in self.r1
            if self.code.syndrome(*initial)==(0,0):cnt['zero_syndrome_logical_failure']+=self.code.logical_masks(*initial)!=(0,0)
        return {'profile':j,'cycles':cycles,'seed':seed,'trials':n,'direct_replays':16,'metrics':dict(cnt),'probe_actions':dict(actions),'confirmation_actions':dict(conf)}

    def replay_witness(self,root):
        d=json.loads((root.parent/'axiom-r12-confirmed-qec'/'confirmation-obstruction.json').read_text())['results']['plain']['strict_collision_witness']
        out=[]
        for e in d['events']:
            self.reset();m=self.m
            o=m.execute(base_faults={d['base_location']:d['base_pauli']},potential_confirmation_faults={'ZX':{e['fault_location']:e['pauli']}})
            rx,rz,known=self.correct(o.history,o.probe_history,o.confirmation_history,o.action,o.confirmation)
            v=(o.x^rx,o.z^rz);q=quotient(self.code,*v)
            v,*_=self.execute(v,{k:0. for k in m.base.counts},0.,1,verify=True)
            out.append({'base_history':o.history,'probe_history':o.probe_history,'confirmation_history':o.confirmation_history,'residual_first':q,'residual_next':quotient(self.code,*v)})
        return out

def main(root,name,n3,n8,forced_only=False,guard=False):
    run=SpacetimeRun(name);out={'schema':'axiom.r13.spacetime-qec/v1','arm':name,'profiles':HOLD,
        'recovery_rates':RECOVERY,'beam':None if run.filter is None else run.filter.beam,'forced':[],'stochastic':[],'witness':run.replay_witness(root)}
    def save():root.joinpath(name+('-fresh-reservoir-panel' if forced_only else '-guard' if guard else '')+'.json').write_text(json.dumps(out,indent=2)+'\n')
    for seed in (() if guard else (941212,941213) if forced_only else (847291,847292)):
        for p in ((None,2) if forced_only else (None,0,2)):
            r=run.forced_late_cycles(seed,256 if forced_only else 512,p);out['forced'].append(r);print(name,r,flush=True);save()
    for j in (() if forced_only else range(len(HOLD))):
        for cycles,n in ((3,n3),(8,n8)):
            r=run.stochastic_spacetime(j,cycles,n,250000 if guard else 0);out['stochastic'].append(r);print(name,r,flush=True);save()
    if run.filter is not None:out['filter_stats']=dict(run.filter.stats)
    out['decoder_stats']=dict(run.m.decoder.stats);save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('arm',choices=ARMS);p.add_argument('--three',type=int,default=3000);p.add_argument('--eight',type=int,default=2000);p.add_argument('--forced-only',action='store_true');p.add_argument('--guard',action='store_true');a=p.parse_args();main(a.out,a.arm,a.three,a.eight,a.forced_only,a.guard)
