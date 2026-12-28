"""Fresh matched stochastic circuit and forced-pair panel; all use observed history."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import argparse,json,math,hashlib,time
from axiom_gtc.streamed_information_qec import *
from axiom_gtc.information_css_schedule import rank_exchange_information_circuit
from axiom_gtc.noisy_flagged_css import AdaptiveFlagCircuit
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.noisy_css_trajectory import logical_probe_state,_physical_pauli
from benchmark_streamed_qec_r11 import build,TRAIN,HOLD,RECOVERY

class Sampler:
    def __init__(self,s,es=None):
        self.s=s;self.events=event_signatures(s) if es is None else es
        by=defaultdict(lambda:defaultdict(list))
        for e in self.events:by[e.kind][e.location].append(e)
        self.groups={k:[sorted(es,key=lambda e:e.pauli) for _,es in sorted(g.items())] for k,g in by.items()}
        self.locations=[group for groups in self.groups.values() for group in groups]
    def draw(self,rng,p,verify=False):
        h=x=z=0;faults={}
        for k,es in self.groups.items():
            rate=p[k]
            if not rate:continue
            logq=math.log1p(-rate);j=-1
            while True:
                j+=1+int(math.log1p(-rng.random())/logq)
                if j>=len(es):break
                e=rng.choice(es[j]);h^=e.history;x^=e.x;z^=e.z
                if verify:faults[e.location]=e.pauli
        return h,x,z,faults

class Arm:
    def __init__(self,name,base,events,probes,actions,table,rounds,mode,positions=None):
        self.name=name;self.base=base;self.code=base.code;self.sampler=Sampler(base,events)
        self.probes=probes;self.actions=actions;self.table=table;self.rounds=rounds;self.mode=mode;self.ps={}
        self.decoder=BranchMAP(base,events,probes,actions,table) if mode=='map2' else None
        self.fallback=None
        if mode=='r10':
            from axiom_gtc.information_css_schedule import TwoEventHistoryFallback
            self.fallback=TwoEventHistoryFallback(events,TRAIN,base.counts,max_pairs=100000)
        self.cache={}
        self.active_actions=Counter(actions.values())
        self.base_bits=len(self.code.sx)+len(self.code.sz)
        self.base_position_map=tuple(range(self.base_bits))*rounds if positions is None else tuple(positions)
        self.radius1={0}
        for q in range(self.code.n):
            for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:self.radius1.add(quotient(self.code,x,z))
        rng=Random(1391)
        for i in range(32):
            x=rng.getrandbits(self.code.n);z=rng.getrandbits(self.code.n)
            r=base.execute(x,z);v=self.input_base(x,z)
            assert(r.history,r.x,r.z)==(v,x,z),(name,v,r)
        # Exact pullback for all candidate followup schedules was checked by their constructors.
    def input_base(self,x,z):
        if not (x or z):return 0
        a,b=self.code.syndrome(x,z)
        return project(a|(b<<len(self.code.sz)),self.base_position_map)
    def action(self,h):return self.actions.get(h,'none')
    def sampler_for(self,a):
        if a not in self.ps:self.ps[a]=Sampler(self.probes[a].schedule)
        return self.ps[a]
    def correct(self,h,q):
        if self.decoder is not None:return self.decoder.correction(h,q)
        v=self.table.get((h,q))
        if v is not None:return (*v,True)
        if self.fallback is not None and h and self.action(h)=='none':
            if h not in self.cache:self.cache[h]=self.fallback.query(h)
            return self.cache[h]
        return 0,0,False
    def execute(self,initial,p,rate,seed,verify=False):
        rng=Random(seed);x,z=initial;bh,dx,dz,bfaults=self.sampler.draw(Random(rng.getrandbits(64)),p,verify)
        h=bh^self.input_base(x,z)
        if verify:
            br=self.base.execute(x,z,bfaults);assert(br.history,br.x,br.z)==(h,x^dx,z^dz)
        x^=dx;z^=dz;a=self.action(h);q=0
        ticks=len(self.base.ticks);cnots=self.base.counts['cnot'];reads=self.base.counts['readout']
        probe_seed=rng.getrandbits(64);rec_seed=rng.getrandbits(64)
        if a!='none':
            pr=self.probes[a];s=pr.schedule
            fh,dx,dz,ff=self.sampler_for(a).draw(Random(probe_seed),p,verify)
            q=fh^pr.observe(quotient(self.code,x,z))
            if verify:
                rr=s.execute(x,z,ff);assert(rr.history,rr.x,rr.z)==(q,x^dx,z^dz)
            x^=dx;z^=dz;ticks+=len(s.ticks);cnots+=s.counts['cnot'];reads+=s.counts['readout']
        rx,rz,known=self.correct(h,q);x^=rx;z^=rz
        if rx or rz:
            rr=Random(rec_seed)
            for site in range(self.code.n):
                if rr.random()<rate:
                    xx,zz=rr.choice(((1,0),(0,1),(1,1)))
                    if (rx|rz)>>site&1:x^=xx<<site;z^=zz<<site
        return (x,z),ticks,cnots,reads,(rx|rz).bit_count(),known,a
    def forced_pairs(self,seed,n,kind):
        rng=Random(seed);out=Counter();sample=self.sampler
        # Probe-triggered single mechanisms conditional sample, not the
        # same location distribution as the base-base stress panel.
        eligible=[e for e in sample.events if self.action(e.history)!='none'] if kind=='base_follow' else None
        if eligible is not None and not eligible:return {'trials':0,'unavailable':'no triggered single mechanisms'}
        for i in range(n):
            if eligible is None:
                aa,bb=rng.sample(sample.locations,2);e=rng.choice(aa);f=rng.choice(bb)
                h=e.history^f.history;x=e.x^f.x;z=e.z^f.z;bf={e.location:e.pauli,f.location:f.pauli};follow={}
            else:
                e=rng.choice(eligible);h=e.history;x=e.x;z=e.z;bf={e.location:e.pauli}
                a=self.action(h);f=rng.choice(rng.choice(self.sampler_for(a).locations));follow={f.location:f.pauli}
            a=self.action(h);q=0
            if a!='none':
                pr=self.probes[a];q=pr.observe(quotient(self.code,x,z))
                if eligible is not None:q^=f.history;x^=f.x;z^=f.z
            if i<32:
                b=self.base.execute(faults=bf);assert b.history==h
                r=b if a=='none' else self.probes[a].schedule.execute(b.x,b.z,follow)
                assert(r.x,r.z)==(x,z)
                if a!='none':assert r.history==q
                out['direct_checks']+=1
            rx,rz,known=self.correct(h,q);v=quotient(self.code,x^rx,z^rz)
            out['strict_failures']+=v!=0;out['outside_radius1']+=v not in self.radius1
            out['unknown']+=not known;out['probe']+=a!='none'
            out['recovery_gates']+=(rx|rz).bit_count()
        return {'trials':n,**out}
    def compact(self,seed,n=32):
        rng=Random(seed);state=logical_probe_state(self.code.k);strict=0
        for e in rng.sample(list(self.sampler.events),n):
            sector=MultiCSSSector(self.code,state);b=self.base.execute(faults={e.location:e.pauli});a=self.action(b.history);q=0
            x,z=b.x,b.z
            if a!='none':
                r=self.probes[a].schedule.execute(x,z);x,z,q=r.x,r.z,r.history
            sector.pauli(x,z);rx,rz,_=self.correct(b.history,q);_physical_pauli(sector,rx,rz,rng,0)
            if quotient(self.code,sector.x,sector.z)==0:
                sector.canonicalize()
                assert abs(abs(sum(a.conjugate()*b for a,b in zip(state,sector.state)))**2-1)<1e-11
                strict+=1
        return {'trials':n,'strict_success':strict}

def main(root,prior_path,n1,n3,only=None):
    rec=json.loads((root/'search.json').read_text());c=rank_exchange_css64()
    prior=AdaptiveFlagCircuit(json.loads(prior_path.read_text()));assert prior.code==c
    pp={'ZX':Probe(prior.follow,tuple(range(52)))};pa={h:'ZX' for h in prior.trigger}
    pt={(h&((1<<prior.base_bits)-1),h>>prior.base_bits):v for h,v in prior._corrections.items()}
    pe=event_signatures(prior.base)
    r10=rank_exchange_information_circuit(pair_fallback=False)
    r10p={a:Probe(s,tuple(range(32)) if a=='Z' else tuple(range(32,52)) if a=='X' else tuple(range(52))) for a,s in r10.probes.items()}
    re=event_signatures(r10.base)
    arms=[Arm('flag17_frozen',prior.base,pe,pp,pa,pt,1,'fixed'),
          Arm('flag17_map2',prior.base,pe,pp,pa,pt,1,'map2'),
          Arm('r10_frozen',r10.base,re,r10p,r10.actions,r10.table,2,'r10'),
          Arm('r10_map2',r10.base,re,r10p,r10.actions,r10.table,2,'map2')]
    indexes=sorted({rec['selected'],rec['selected_one_round']})
    for i in indexes:
        row=rec['design'][i];b,es,ps,ac,ta,_=build(c,row['width'],row['rounds'],row['seeds'])
        arms.append(Arm(f"stream{row['width']}_{row['rounds']}round_map2",b,es,ps,ac,ta,row['rounds'],'map2'))
    # The 20-ancilla one-round Pareto alternative is fixed as an explicitly
    # broader-width arm before any stochastic holdout results are collected.
    for i,row in enumerate(rec['design']):
        if row['width']==20 and row['rounds']==1 and i not in indexes:
            b,es,ps,ac,ta,_=build(c,row['width'],row['rounds'],row['seeds'])
            arms.append(Arm('stream20_1round_map2',b,es,ps,ac,ta,1,'map2'))
    sr=json.loads((root/'sentinel-search.json').read_text())
    row=sr['development'][sr['selected_narrow']]
    if row['axes']!='ZX' or row['budget'] or row['width']!=rec['design'][rec['selected']]['width']:
        b,pos,_,_=sentinel_base(c,row['width'],row['seeds'],row['axes'],row['budget'])
        es=event_signatures(b);ps=candidate_probes(c,row['width'],*row['seeds']);ac,ta=select_probes(b,es,ps,TRAIN)
        arms.append(Arm(f"stream{row['width']}_{row['axes']}_sentinel{row['budget']}_map2",b,es,ps,ac,ta,1,'map2',positions=pos))
    if only:arms=[a for a in arms if a.name==only]
    if not arms:raise ValueError("unknown arm")
    out={'schema':'axiom.r11.streamed-comparison/v1','profiles':HOLD,'recovery_rates':RECOVERY,
         'designs':{},'panels':[],'prior_sha256':hashlib.sha256(prior_path.read_bytes()).hexdigest()}
    for arm in arms:
        print('arm',arm.name,flush=True)
        a={'width':arm.base.max_wire,'base_ticks':len(arm.base.ticks),'base_counts':arm.base.counts,
           'probe_actions':dict(arm.active_actions),'forced':[],'compact':arm.compact(202701)}
        for seed in (82221,82222):
            for kind in ('base_base','base_follow'):
                r=arm.forced_pairs(seed,512 if kind=='base_base' else 256,kind)
                a['forced'].append({'seed':seed,'kind':kind,**r})
                print('forced',arm.name,kind,seed,r,flush=True)
        out['designs'][arm.name]=a
        for j,p in enumerate(HOLD):
            for cycles,n in ((1,n1),(3,n3)):
                seed=2601280+j*100+cycles;master=Random(seed);cnt=Counter();chosen=Counter()
                for shot in range(n):
                    initial=(0,0)
                    for cy in range(cycles):
                        v,t,g,reads,r,known,a=arm.execute(initial,p,RECOVERY[j],master.getrandbits(64),verify=shot<16)
                        initial=v;cnt.update(ticks=t,cnot=g,readouts=reads,recovery_gates=r,unknown=int(not known))
                        chosen[a]+=1;q=quotient(c,*v);cnt['cycle_failures']+=q!=0
                    q=quotient(c,*initial);cnt['final_failures']+=q!=0;cnt['outside_radius1']+=q not in arm.radius1
                    # Distinguish logical residual only in zero-syndrome outputs.
                    if c.syndrome(*initial)==(0,0):cnt['zero_syndrome_logical_failure']+=c.logical_masks(*initial)!=(0,0)
                row={'arm':arm.name,'profile':j,'cycles':cycles,'seed':seed,'trials':n,'direct_replays':16,
                     'metrics':dict(cnt),'probe_counts':dict(chosen)}
                out['panels'].append(row);print(row,flush=True)
        if arm.decoder is not None:out['designs'][arm.name]['map_stats']=dict(arm.decoder.stats)
        (root/(f'comparison-{only}.json' if only else 'comparison.json')).write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('prior',type=Path);p.add_argument('--one',type=int,default=12000);p.add_argument('--three',type=int,default=6000);p.add_argument('--only');a=p.parse_args();main(a.root,a.prior,a.one,a.three,a.only)
