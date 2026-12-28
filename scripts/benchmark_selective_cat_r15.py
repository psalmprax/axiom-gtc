"""Actual full R13 replay with selective heralded base or conditional probes."""
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import argparse,json,math
from axiom_gtc.selective_cat_spacetime_qec import *
from axiom_gtc.confirmed_information_qec import rank_exchange_confirmed_circuit
from axiom_gtc.spacetime_information_qec import SpacetimeDecoder
from axiom_gtc.streamed_information_qec import quotient
from compare_streamed_qec_r11 import Sampler
from benchmark_information_css_schedule_r10 import HOLD
from benchmark_heralded_cat_r14 import radius_sets
from benchmark_heralded_noise_r14 import actual_batch

RECOVERY=[1e-4,1e-4,5e-4,1e-4]

class Run:
    def __init__(self,root,arm):
        self.arm=arm;self.root=root;self.evidence={}
        if arm=='r13':
            m=rank_exchange_confirmed_circuit(20,policy='adaptive');ef={}
        elif arm in ('probe4','probeall'):
            m,ef,self.evidence=guarded_probe_model(4 if arm=='probe4' else 64)
        else:
            rec=json.loads((root/'search.json').read_text());r=rec['designs'][rec['selected_guarded']]
            m,ev,n=build_selective_model(tuple((a,tuple(ids)) for a,ids in r['groups']),selected=tuple(r['selected_cat']),segments=r['segments'],seeds=tuple(r['seeds']))
            ef={};self.evidence={'design':r['name'],'single_rejections':n}
        self.m=m;self.code=m.code;self.filter=build_selective_filter(m,ef);self.r1,self.r2=radius_sets(m.code)
        self.samplers={};self.selected=tuple(self.evidence.get('selected',()))
        # Match forced cases on the four preregistered probe names, even
        # for the wider all-single-probe challenger.
        if arm!='baseguard':
            if arm=='r13':names,_=select_guarded_probe_names(m,event_signatures(m.base),4)
            else:names=self.selected[:4]
            self.matched=names
            self.eligible=sorted((e for e in event_signatures(m.base) if m.actions.get(e.history,'none') in names),key=lambda e:(e.location,e.pauli))
        self.base_events=event_signatures(m.base.nominal if isinstance(m.base,SelectiveCatBase) else m.base)

    def sampler(self,s):
        nominal=getattr(s,'nominal',s)
        if id(nominal) not in self.samplers:self.samplers[id(nominal)]=Sampler(nominal)
        return self.samplers[id(nominal)]

    def stage(self,s,x,z,ideal,p,rng,verify=False):
        nominal=getattr(s,'nominal',s);h,dx,dz,ff=self.sampler(s).draw(rng,p,True);h^=ideal
        if isinstance(s,SelectiveCatBase) and h&s.flags:
            suffix={loc:e for loc,e in s.rejected.draw_faults(rng,p).items() if loc not in s.reject_prefix}
            rf=s.retry.accepted.draw_faults(rng,p)
            rprefix={o.location for t in s.retry.rejected.ticks[:s.retry.prefix_ticks] for o in t}
            rs={loc:e for loc,e in s.retry.rejected.draw_faults(rng,p).items() if loc not in rprefix}
            r=s.execute_detailed(x,z,faults=ff,reject_suffix=suffix,retry_faults=rf,retry_reject_suffix=rs)
            return r,r.retries
        if isinstance(s,HeraldedProbeSchedule) and h&s.flags:
            b=s.batch;prefix={o.location for t in b.rejected.ticks[:b.prefix_ticks] for o in t}
            suffix={loc:e for loc,e in b.rejected.draw_faults(rng,p).items() if loc not in prefix}
            rf=b.accepted.draw_faults(rng,p);rs={loc:e for loc,e in b.rejected.draw_faults(rng,p).items() if loc not in prefix}
            r=s.execute_detailed(x,z,faults=ff,reject_suffix=suffix,retry_faults=rf,retry_reject_suffix=rs)
            return r,r.retries
        if verify:
            r=nominal.execute(x,z,ff);assert(r.history,r.x,r.z)==(h,x^dx,z^dz)
        return HybridResult(h,x^dx,z^dz,len(nominal.ticks),nominal.counts['cnot'],0,False),0

    def execute(self,initial,p,rate,seed,verify=False):
        m=self.m;ix,iz=initial;rng=Random(seed);rb=Random(rng.getrandbits(64));rp=Random(rng.getrandbits(64));rc=Random(rng.getrandbits(64));rr=Random(rng.getrandbits(64))
        base,_=self.stage(m.base,ix,iz,getattr(self,'base_response',lambda j:j&((1<<(len(self.code.sx)+len(self.code.sz)))-1))(quotient(self.code,ix,iz)),p,rb,verify)
        h=base.history;x,z=base.x,base.z;ticks=base.ticks;cnots=base.cnots;retries=base.retries;aborted=base.aborted
        a=m.actions.get(h,'none');q=r=0;b='none'
        if not aborted and a!='none':
            pr=m.probes[a];out,_=self.stage(pr.schedule,x,z,pr.observe(quotient(self.code,x,z)),p,rp,verify)
            q,x,z=out.history,out.x,out.z;ticks+=out.ticks;cnots+=out.cnots;retries+=out.retries;aborted=out.aborted
        if not aborted:
            b=m.decoder.confirmation(h,q)
            if b!='none':
                cr=m.confirmations[b];out,_=self.stage(cr.schedule,x,z,cr.observe(quotient(self.code,x,z)),p,rc,verify)
                r,x,z=out.history,out.x,out.z;ticks+=out.ticks;cnots+=out.cnots;retries+=out.retries;aborted=out.aborted
        if aborted:
            self.filter.reset();return (x,z),ticks,cnots,0,False,a,b,retries,True
        k=self.filter.correction(h,q,r,a,b);rx,rz=k.correction_x,k.correction_z;x^=rx;z^=rz
        for site in range(self.code.n):
            if (rx|rz)>>site&1 and rr.random()<rate:
                xx,zz=rr.choice(((1,0),(0,1),(1,1)));x^=xx<<site;z^=zz<<site
        return (x,z),ticks,cnots,(rx|rz).bit_count(),k.known,a,b,retries,False

    def forced_selected(self,seed,n,profile):
        m=self.m;rng=Random(seed);cnt=Counter();groups={}
        for i in range(n):
            self.filter.reset();e=rng.choice(self.eligible);h=e.history;a=m.actions[h];pr=m.probes[a];ss=self.sampler(pr.schedule)
            if a not in groups:
                g=defaultdict(list)
                for f in ss.events:
                    op=ss.s.locations[f.location]
                    if f.kind=='cnot' and min(op.wires)<self.code.n:g[min(op.wires)].append(f)
                groups[a]=[sorted(v,key=lambda e:e.pauli) for _,v in sorted(g.items())]
            f=rng.choice(rng.choice(groups[a]));x,z=e.x^f.x,e.z^f.z;q=pr.observe(e.joint)^f.history
            cnt['probe_raw_outside_r1']+=f.joint not in self.r1;cnt['probe_raw_outside_r2']+=f.joint not in self.r2
            if i<32:
                actual=ss.s.execute(e.x,e.z,{f.location:f.pauli});assert(actual.history,actual.x,actual.z)==(q,x,z)
                cnt['direct_probes']+=1
            b=m.decoder.confirmation(h,q);r=0;cnots=ss.s.counts['cnot'];ticks=len(ss.s.ticks)
            p=HOLD[profile];rr=Random(rng.getrandbits(64));rec=Random(rng.getrandbits(64))
            if b!='none':
                cr=m.confirmations[b];out,_=self.stage(cr.schedule,x,z,cr.observe(quotient(self.code,x,z)),p,rr,verify=i<32)
                r,x,z=out.history,out.x,out.z;cnots+=out.cnots;ticks+=out.ticks;cnt['confirmed']+=1
            k=self.filter.correction(h,q,r,a,b);rx,rz=k.correction_x,k.correction_z;x^=rx;z^=rz
            for site in range(self.code.n):
                if (rx|rz)>>site&1 and rec.random()<RECOVERY[profile]:
                    xx,zz=rec.choice(((1,0),(0,1),(1,1)));x^=xx<<site;z^=zz<<site
            j=quotient(self.code,x,z);cnt['first_failures']+=j!=0;cnt['first_outside_r1']+=j not in self.r1
            cnt['probe_confirm_cnots']+=cnots;cnt['probe_confirm_ticks']+=ticks
            v,t,g,recg,known,aa,bb,retries,aborted=self.execute((x,z),p,RECOVERY[profile],rng.getrandbits(64),verify=i<32)
            j=quotient(self.code,*v);cnt['next_failures']+=bool(j or aborted);cnt['next_outside_r1']+=j not in self.r1 or aborted
        return {'seed':seed,'trials':n,'profile':profile,'metrics':dict(cnt)}

    def stochastic(self,j,cycles,n,*,seed_offset=0):
        p=HOLD[j];rate=RECOVERY[j];seed=15202800+j*100+cycles+seed_offset;master=Random(seed);cnt=Counter();actions=Counter()
        for shot in range(n):
            v=(0,0);self.filter.reset();abort=False
            for cy in range(cycles):
                v,t,g,rec,known,a,b,retries,aborted=self.execute(v,p,rate,master.getrandbits(64),verify=shot<16)
                cnt.update(ticks=t,cnot=g,recovery_gates=rec,unknown=int(not known),retries=retries)
                actions[a]+=1;abort|=aborted
                cnt['cycle_failures']+=bool(quotient(self.code,*v) or aborted)
                if aborted:break
            jnt=quotient(self.code,*v);cnt['final_failures']+=bool(jnt or abort);cnt['outside_radius1']+=jnt not in self.r1 or abort;cnt['aborted']+=abort
            if self.code.syndrome(*v)==(0,0):cnt['zero_syndrome_logical_failure']+=self.code.logical_masks(*v)!=(0,0)
        return {'profile':j,'cycles':cycles,'seed':seed,'trials':n,'metrics':dict(cnt),'probe_actions':dict(actions),'direct_replays':16}

    def certificate(self):
        out={}
        for a in self.selected:
            p=self.m.probes[a];ev,n=p.schedule.effective_events();ordinary=[e for e in ev if e.kind!='correlated_idle']
            out[a]={'ordinary':len(ordinary),'outside_radius1':sum(e.joint not in self.r1 for e in ordinary),
                    'correlated_outside_radius2':sum(e.kind=='correlated_idle' and e.joint not in self.r2 for e in ev),
                    'direct_rejected_singletons':n}
        return out

def main(root,arm,n3,n8):
    run=Run(root,arm);out={'schema':'axiom.r15.selective-qec/v1','arm':arm,'profiles':HOLD,'recovery_rates':RECOVERY,
        'evidence':run.evidence,'singleton_probe_certificate':run.certificate(),'forced':[],'stochastic':[]}
    def save():root.joinpath(arm+'.json').write_text(json.dumps(out,indent=2)+'\n')
    if arm!='baseguard':
        for seed in (510277,510278):
            for profile in (0,2):
                r=run.forced_selected(seed,512,profile);out['forced'].append(r);print(arm,r,flush=True);save()
    for j in range(len(HOLD)):
        for cycles,n in ((3,n3),(8,n8)):
            r=run.stochastic(j,cycles,n);out['stochastic'].append(r);print(arm,r,flush=True);save()
    out['filter_stats']=dict(run.filter.stats);out['decoder_stats']=dict(run.m.decoder.stats);save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('arm');p.add_argument('--three',type=int,default=2000);p.add_argument('--eight',type=int,default=1500);a=p.parse_args();main(a.out,a.arm,a.three,a.eight)
