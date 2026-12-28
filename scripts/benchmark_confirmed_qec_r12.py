"""Fresh matched cross-stage forced faults and full stochastic recovery."""
import argparse,json,math,time
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
from axiom_gtc.confirmed_information_qec import *
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.noisy_css_trajectory import logical_probe_state,_physical_pauli
from axiom_gtc.multi_css_sector import MultiCSSSector
from compare_streamed_qec_r11 import Sampler
from benchmark_information_css_schedule_r10 import HOLD

RECOVERY=[1e-4,1e-4,5e-4,1e-4]
ARMS={'plain_none':(False,'none'),'flag_none':(True,'none'),'plain_always':(False,'always'),
      'plain_adaptive':(False,'adaptive'),'flag_adaptive':(True,'adaptive'),
      'plain_flagconfirm':(False,'adaptive')}

class Run:
    def __init__(self,name):
        flag,policy=ARMS[name];m=rank_exchange_confirmed_circuit(20,flag_first=flag,flag_confirmation=(name=='plain_flagconfirm'),policy=policy)
        self.m=m;self.code=m.code;self.name=name;self.base=Sampler(m.base);self.probes={};self.conf={};self.cnot={}
        self.r1={0}
        for q in range(self.code.n):
            for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:self.r1.add(quotient(self.code,x,z))
        self.eligible=sorted((e for e in self.base.events if m.actions.get(e.history,'none')!='none'),key=lambda e:(e.location,e.pauli))
    def sampler(self,a,confirmation=False):
        cache=self.conf if confirmation else self.probes;pool=self.m.confirmations if confirmation else self.m.probes
        if a not in cache:cache[a]=Sampler(pool[a].schedule)
        return cache[a]
    def data_interactions(self,a):
        # Canonical key: primary check readout slot and physical data site.
        # Extra flag CNOTs are excluded. Both plain/flag variants have
        # identical keys and Pauli domains on every check/data interaction.
        if a in self.cnot:return self.cnot[a]
        s=self.sampler(a);anc={};keys={}
        for op in reversed(s.s._ops):
            if op.kind=='readout':anc[op.wires[0]]=op.obs
            elif op.kind=='prep':anc.pop(op.wires[0],None)
            elif op.kind=='cnot' and min(op.wires)<self.code.n:
                keys[op.location]=(anc[max(op.wires)],min(op.wires))
        groups=defaultdict(list)
        for e in s.events:
            if e.location in keys:groups[keys[e.location]].append(e)
        result=[sorted(g,key=lambda e:e.pauli) for _,g in sorted(groups.items())]
        assert len(result)==sum((self.code.sz[i] if i<len(self.code.sz) else self.code.sx[i-len(self.code.sz)]).bit_count() for i in self.m.probes[a].positions)
        self.cnot[a]=result;return result
    def forced(self,seed,n,kind):
        rng=Random(seed);cnt=Counter();m=self.m
        for i in range(n):
            # For first-probe faults, identical base faults across arms.
            e=rng.choice(self.eligible);h=e.history;a=m.actions[h];pr=m.probes[a]
            x,z=e.x,e.z;q=pr.observe(e.joint);ff={};cf={};f=None
            if kind in ('base_probe_uniform','base_probe_data','three'):
                groups=self.data_interactions(a) if kind=='base_probe_data' else self.sampler(a).locations
                f=rng.choice(rng.choice(groups));q^=f.history;x^=f.x;z^=f.z;ff={f.location:f.pauli}
            b=m.decoder.confirmation(h,q);r=0
            if kind=='base_confirm' and b=='none':
                cnt['not_confirmed']+=1;continue
            if b!='none':
                cr=m.confirmations[b];r=cr.observe(quotient(self.code,x,z))
                if kind in ('base_confirm','three'):
                    g=rng.choice(rng.choice(self.sampler(b,True).locations));r^=g.history;x^=g.x;z^=g.z;cf={g.location:g.pauli}
                cnt['confirmed']+=1
                cnt['confirm_cnots']+=cr.schedule.counts['cnot'];cnt['confirm_ticks']+=len(cr.schedule.ticks)
            rx,rz,known=m.decoder.correction(h,q,r,b);j=quotient(self.code,x^rx,z^rz)
            cnt['executed']+=1;cnt['strict_failures']+=j!=0;cnt['outside_radius1']+=j not in self.r1;cnt['unknown']+=not known
            if i<32:
                o=m.execute(base_faults={e.location:e.pauli},potential_probe_faults={a:ff},potential_confirmation_faults={b:cf})
                assert(o.history,o.action,o.probe_history,o.confirmation,o.confirmation_history,o.x,o.z,o.correction_x,o.correction_z)==(h,a,q,b,r,x,z,rx,rz)
                cnt['actual_direct_replays']+=1
            if kind=='base_probe_data':cnt['flagged_probe_observation']+=q>>len(pr.positions)!=0
        return {'seed':seed,'kind':kind,'attempted':n,**cnt}

    def execute(self,initial,p,rate,seed,verify=False):
        m=self.m;ix,iz=initial;rng=Random(seed)
        draw_base=Random(rng.getrandbits(64));draw_probe=Random(rng.getrandbits(64));draw_confirm=Random(rng.getrandbits(64));recseed=rng.getrandbits(64)
        bh,dx,dz,bf=self.base.draw(draw_base,p,verify)
        j=quotient(self.code,ix,iz);h=bh^(j&((1<<52)-1));x=ix^dx;z=iz^dz
        a=m.actions.get(h,'none');q=r=0;ff={};cf={};ticks=len(m.base.ticks);cnots=m.base.counts['cnot'];reads=m.base.counts['readout']
        if a!='none':
            pr=m.probes[a];fh,dx,dz,ff=self.sampler(a).draw(draw_probe,p,verify)
            q=fh^pr.observe(quotient(self.code,x,z));x^=dx;z^=dz;ticks+=len(pr.schedule.ticks);cnots+=pr.schedule.counts['cnot'];reads+=pr.schedule.counts['readout']
        b=m.decoder.confirmation(h,q)
        if b!='none':
            cr=m.confirmations[b];rh,dx,dz,cf=self.sampler(b,True).draw(draw_confirm,p,verify)
            r=rh^cr.observe(quotient(self.code,x,z));x^=dx;z^=dz;ticks+=len(cr.schedule.ticks);cnots+=cr.schedule.counts['cnot'];reads+=cr.schedule.counts['readout']
        rx,rz,known=m.decoder.correction(h,q,r,b)
        if verify:
            o=m.execute(ix,iz,base_faults=bf,potential_probe_faults={a:ff},potential_confirmation_faults={b:cf})
            assert(o.history,o.action,o.probe_history,o.confirmation,o.confirmation_history,o.x,o.z,o.correction_x,o.correction_z)==(h,a,q,b,r,x,z,rx,rz)
        x^=rx;z^=rz
        if rx or rz:
            rr=Random(recseed)
            for site in range(self.code.n):
                if rr.random()<rate:
                    xx,zz=rr.choice(((1,0),(0,1),(1,1)))
                    if (rx|rz)>>site&1:x^=xx<<site;z^=zz<<site
        return (x,z),ticks,cnots,reads,(rx|rz).bit_count(),known,a,b

    def stochastic(self,j,cycles,n):
        p=HOLD[j];rate=RECOVERY[j];seed=9108270+j*100+cycles;master=Random(seed);cnt=Counter();actions=Counter();conf=Counter()
        for shot in range(n):
            initial=(0,0)
            for cy in range(cycles):
                v,t,g,reads,r,known,a,b=self.execute(initial,p,rate,master.getrandbits(64),verify=shot<16)
                initial=v;cnt.update(ticks=t,cnot=g,readouts=reads,recovery_gates=r,unknown=int(not known))
                actions[a]+=1;conf[b]+=1;joint=quotient(self.code,*v);cnt['cycle_failures']+=joint!=0
            joint=quotient(self.code,*initial);cnt['final_failures']+=joint!=0;cnt['outside_radius1']+=joint not in self.r1
            if self.code.syndrome(*initial)==(0,0):cnt['zero_syndrome_logical_failure']+=self.code.logical_masks(*initial)!=(0,0)
        return {'profile':j,'cycles':cycles,'seed':seed,'trials':n,'direct_replays':16,'metrics':dict(cnt),'probe_actions':dict(actions),'confirmation_actions':dict(conf)}

    def compact(self,n=32):
        rng=Random(39722);state=logical_probe_state(self.code.k);strict=0
        for e in rng.sample(self.eligible,n):
            sector=MultiCSSSector(self.code,state);o,g,f=self.m.apply_to_sector(sector,base_faults={e.location:e.pauli})
            if quotient(self.code,sector.x,sector.z)==0:
                sector.canonicalize()
                assert abs(abs(sum(a.conjugate()*b for a,b in zip(state,sector.state)))**2-1)<1e-11
                strict+=1
        return {'trials':n,'strict_success':strict}

def main(root,name,n1,n3):
    run=Run(name);out={'schema':'axiom.r12.confirmed-qec/v1','arm':name,'profiles':HOLD,'recovery_rates':RECOVERY,
        'base_counts':run.m.base.counts,'base_ticks':len(run.m.base.ticks),'width':run.m.base.max_wire,
        'compact':run.compact(),'forced':[],'stochastic':[]}
    def save():root.joinpath(name+'.json').write_text(json.dumps(out,indent=2)+'\n')
    for seed in (519081,519082):
        for kind,n in [('base_probe_data',512),('base_probe_uniform',512),('base_confirm',512),('three',256)]:
            if name in ('plain_none','flag_none') and kind=='base_confirm':continue
            r=run.forced(seed,n,kind);out['forced'].append(r);print(name,r,flush=True);save()
    save()
    for j in range(len(HOLD)):
        for cycles,n in ((1,n1),(3,n3)):
            r=run.stochastic(j,cycles,n);out['stochastic'].append(r);print(name,r,flush=True);save()
    out['decoder_stats']=dict(run.m.decoder.stats)
    out['probe_resources']={a:{'ticks':len(p.schedule.ticks),'counts':p.schedule.counts,'width':p.schedule.max_wire} for a,p in run.m.probes.items()}
    save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('arm',choices=ARMS);p.add_argument('--one',type=int,default=8000);p.add_argument('--three',type=int,default=4000);a=p.parse_args();main(a.out,a.arm,a.one,a.three)
