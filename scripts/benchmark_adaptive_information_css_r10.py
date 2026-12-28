"""Actual syndrome measurement design: select an axis only when informative."""
import json,sys,math
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import numpy as np
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.information_css_schedule import (base_layers,make_schedule,make_groups,event_signatures,
    observation_game,adaptive_probe_policy,probe_observation,policy_bounds,AdaptiveInformationCircuit,TwoEventHistoryFallback)
from benchmark_information_css_schedule_r10 import TRAIN,HOLD,packed

def groups(events):
    g=defaultdict(lambda:defaultdict(list))
    for e in events:g[e.kind][e.location].append(e)
    return {k:[sorted(es,key=lambda e:e.pauli) for _,es in sorted(v.items())] for k,v in g.items()}

class Sampler:
    def __init__(self,s):
        self.s=s;self.events=event_signatures(s);self.groups=groups(self.events)
    def draw(self,rng,p,return_faults=False):
        h=x=z=0;faults={}
        for k,es in self.groups.items():
            rate=p[k]
            if not rate:continue
            logq=math.log1p(-rate);j=-1
            while True:
                j+=1+int(math.log1p(-rng.random())/logq)
                if j>=len(es):break
                e=rng.choice(es[j]);h^=e.history;x^=e.x;z^=e.z
                if return_faults:faults[e.location]=e.pauli
        return h,x,z,faults

def main(root, bounds_only=False):
    rec=json.loads((root/'receipt.json').read_text());c=rank_exchange_css64();layers=base_layers(c)
    order=rec['design'][rec['selected']]['orders']
    base,primary=make_schedule(c,layers,order[:4])
    probes={}
    for a,items in [('Z',[(0,order[4])]),('X',[(1,order[5])]),('ZX',[(0,order[4]),(1,order[5])])]:
        probes[a],p=make_groups(c,layers,items);probes[a].ideal_certificate(p)
    base.ideal_certificate(primary);events=event_signatures(base)
    actions,table=adaptive_probe_policy(base,events,probes,TRAIN)
    fixed_two=observation_game(events,TRAIN,base.counts)['table']
    fixed,primary=make_schedule(c,layers,order);fixed.ideal_certificate(primary)
    fixed_events=event_signatures(fixed);fixed_three=observation_game(fixed_events,TRAIN,fixed.counts)['table']
    # Under complete clean third round, observation is a projection of terminal syndrome.
    # Convert full history keys into split (base,follow) keys without fitting.
    hbits=base.obs_limit;mask=(1<<hbits)-1
    three_table={(h&mask,h>>hbits):v for h,v in fixed_three.items()}
    two_table={(h,0):v for h,v in fixed_two.items()}
    recovery_rates=[1e-4,1e-4,5e-4,1e-4]
    runtime=AdaptiveInformationCircuit(base,probes,actions,table)
    runtime_matches=0
    for e in Random(111932).sample(events,128):
        r=runtime.execute(base_faults={e.location:e.pauli})
        expected_action=actions.get(e.history,'none')
        assert r.action==expected_action and r.probe_history==probe_observation(e.joint,c,expected_action)
        assert (r.x,r.z)==(e.x,e.z)
        runtime_matches+=1
    noisy_bounds={'adaptive':policy_bounds(base,events,probes,actions,table,HOLD,recovery_rates=recovery_rates),
                  'two':policy_bounds(base,events,probes,{},two_table,HOLD,recovery_rates=recovery_rates),
                  'three':policy_bounds(fixed,fixed_events,{}, {},{(h,0):v for h,v in fixed_three.items()},HOLD,recovery_rates=recovery_rates)}
    out={'schema':'axiom.r10.adaptive-probe/v1' ,'source_candidate':rec['selected'],'recovery_rates':recovery_rates,'noisy_recovery_bounds':noisy_bounds,'runtime_direct_checks':runtime_matches,'training_profiles':TRAIN,
         'holdout_profiles':HOLD,'base_counts':base.counts,'base_ticks':len(base.ticks),
         'probe_counts':{k:v.counts for k,v in probes.items()},'probe_ticks':{k:len(v.ticks) for k,v in probes.items()},
         'policy_histories':dict(Counter(actions.values())),
         'adaptive_bounds':policy_bounds(base,events,probes,actions,table,HOLD),
         'fixed_two_bounds':policy_bounds(base,events,probes,{},two_table,HOLD),
         'fixed_three_bounds':rec['evaluation']['selected']['holdout_fixed_decoder'],
         'policy':{str(k):v for k,v in actions.items() if v!='none'}}
    print('bounds',out['policy_histories'],out['adaptive_bounds'],flush=True)
    if bounds_only:
        previous=json.loads((root/'adaptive-receipt.json').read_text())
        previous.update(out)
        (root/'adaptive-receipt.json').write_text(json.dumps(previous,indent=2)+'\n')
        return
    bs=Sampler(base);ps={a:Sampler(s) for a,s in probes.items()}
    def input_obs(x,z,action):
        a,b=c.syndrome(x,z)
        if action=='base':return (a|(b<<len(c.sz)))*(1+(1<<(len(c.sx)+len(c.sz))))
        return probe_observation(a|(b<<len(c.sz)),c,action)
    arms=('two','three','adaptive','adaptive_pair')
    fallback=TwoEventHistoryFallback(events,TRAIN,base.counts,max_pairs=100000)
    pair_cache={}
    def execute(arm,initial,draws,p,seed,verify=False):
        ix,iz=initial
        bh,dx,dz,bfaults=draws['base'];h=bh^input_obs(ix,iz,'base');x=ix^dx;z=iz^dz
        if verify:
            br=base.execute(ix,iz,bfaults);assert(br.history,br.x,br.z)==(h,x,z)
        a='none' if arm=='two' else 'ZX' if arm=='three' else actions.get(h,'none')
        q=0;ticks=len(base.ticks);gates=base.counts['cnot']
        if a!='none':
            fh,dx,dz,faults=draws[a];q=fh^input_obs(x,z,a)
            if verify:
                fr=probes[a].execute(x,z,faults)
                assert(fr.history,fr.x,fr.z)==(q,x^dx,z^dz)
            x^=dx;z^=dz;ticks+=len(probes[a].ticks);gates+=probes[a].counts['cnot']
        tab=two_table if arm=='two' else three_table if arm=='three' else table
        rx,rz=tab.get((h,q),(0,0));known=(h,q) in tab
        if arm=='adaptive_pair' and not known and h and a=='none':
            if h not in pair_cache:pair_cache[h]=fallback.query(h)
            rx,rz,known=pair_cache[h]
        x^=rx;z^=rz
        rr=Random(seed);rec_gates=(rx|rz).bit_count()
        for bit in range(c.n):
            if rr.random()<p['recovery']:
                a1,b1=rr.choice(((1,0),(0,1),(1,1)))
                if (rx|rz)>>bit&1:x^=a1<<bit;z^=b1<<bit
        return (x,z),ticks,gates,rec_gates,known
    # Fresh paired full Bernoulli circuits, independently sampled each
    # cycle. All arms receive same physical base faults, and same potential
    # probe fault pool. X/Z/ZX pools use independent group seeds.
    panels=[]
    for j,p in enumerate(HOLD):
        for cycles,trials in [(1,20000),(3,10000)]:
            seed=19630+j*100+cycles;master=Random(seed)
            counts={a:Counter() for a in arms};pairs=Counter()
            for shot in range(trials):
                initial={a:(0,0) for a in arms}
                for cy in range(cycles):
                    p1={**p,'recovery':1e-4 if j!=2 else 5e-4}
                    draw={k:s.draw(Random(master.getrandbits(64)),p,return_faults=shot<64)
                          for k,s in [('base',bs),*ps.items()]}
                    rseed=master.getrandbits(64)
                    for a in arms:
                        v,t,g,r,known=execute(a,initial[a],draw,p1,rseed,verify=shot<64)
                        initial[a]=v
                        counts[a].update(ticks=t,cnot=g,recovery_gates=r,unknown=int(not known))
                        counts[a]['cycle_failures']+=int(packed(c,*v)!=0)
                bad={a:packed(c,*initial[a])!=0 for a in arms}
                for a in arms:counts[a]['final_failures']+=bad[a]
                pairs['adaptive_only_failure']+=bad['adaptive'] and not bad['three']
                pairs['three_only_failure']+=bad['three'] and not bad['adaptive']
                pairs['fallback_only_failure']+=bad['adaptive_pair'] and not bad['adaptive']
                pairs['no_fallback_only_failure']+=bad['adaptive'] and not bad['adaptive_pair']
            row={'profile_index':j,'cycles':cycles,'trials':trials,'seed':seed,'arms':dict(counts),'paired':dict(pairs),
                 'independent_forward_replay_trials':64}
            panels.append(row);print(row,flush=True)
    out['stochastic_panels']=panels
    (root/'adaptive-receipt.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]), '--bounds-only' in sys.argv[2:])
