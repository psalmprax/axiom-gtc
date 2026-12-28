"""Fresh forced-two-location test for bounded observed-history fallback."""
from random import Random
from collections import Counter
import json,sys,time
from pathlib import Path
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.information_css_schedule import (base_layers,make_schedule,make_groups,event_signatures,
    adaptive_probe_policy,probe_observation,TwoEventHistoryFallback,AdaptiveInformationCircuit,observation_game)
from benchmark_information_css_schedule_r10 import TRAIN,packed
from benchmark_adaptive_information_css_r10 import groups

def main(root):
    c=rank_exchange_css64();layers=base_layers(c)
    src=json.loads((root/'receipt.json').read_text());o=src['design'][src['selected']]['orders']
    base,p=make_schedule(c,layers,o[:4]);base.ideal_certificate(p)
    probes={a:make_groups(c,layers,g)[0] for a,g in [('Z',[(0,o[4])]),('X',[(1,o[5])]),('ZX',[(0,o[4]),(1,o[5])])]}
    es=event_signatures(base);acts,table=adaptive_probe_policy(base,es,probes,TRAIN)
    fallback=TwoEventHistoryFallback(es,TRAIN,base.counts,max_pairs=100000)
    model=AdaptiveInformationCircuit(base,probes,acts,table,pair_fallback=fallback)
    # First-order actions and corrections are byte-for-byte identical; fallback
    # cannot touch any base history in the training table.
    assert all((h,probe_observation(e.joint,c,acts.get(h,'none'))) in table
               for e in es for h in [e.history] if h != 0)
    # For nonzero base histories with no first-order observation, choose
    # pair-maximum class. Direct physical replay on a fresh subset.
    byloc=[v for g in groups(es).values() for v in g]
    out=[]
    for seed in [487145,487146]:
        rng=Random(seed);cnt=Counter();tt=0.;cache={}
        for i in range(4096):
            aa,bb=rng.sample(byloc,2);a=rng.choice(aa);b=rng.choice(bb)
            h=a.history^b.history;j=a.joint^b.joint;x=a.x^b.x;z=a.z^b.z
            act=acts.get(h,'none');q=probe_observation(j,c,act)
            rx,rz=table.get((h,q),(0,0));before=packed(c,x^rx,z^rz)!=0
            nrx,nrz,known=rx,rz,(h,q) in table
            if h and not known and act=='none':
                if h not in cache:
                    t=time.perf_counter();cache[h]=fallback.query(h);tt+=time.perf_counter()-t
                nrx,nrz,known=cache[h];cnt['queries']+=1;cnt['recognized']+=known
            after=packed(c,x^nrx,z^nrz)!=0
            cnt['old_failure']+=before;cnt['new_failure']+=after
            cnt['new_only_failure']+=after and not before;cnt['old_only_failure']+=before and not after
            if i<32:
                r=model.execute(base_faults={a.location:a.pauli,b.location:b.pauli})
                assert(r.base_history,r.probe_history,r.x,r.z,r.correction_x,r.correction_z)==(h,q,x,z,nrx,nrz)
                cnt['direct_replays']+=1
        row={'seed':seed,'pair_trials':4096,'query_seconds':tt,'unique_queries':len(cache),**cnt}
        out.append(row);print(row,flush=True)
    (root/'pair-fallback-receipt.json').write_text(json.dumps({'schema':'axiom.r10.pair-fallback/v1','source_candidate':src['selected'],'panels':out,
        'semantics':'uniform distinct base location pairs, clean conditional probe, noiseless physical recovery; fallback uses only unrecognized base history, exact order-two mixture within cap; no full two-fault guarantee'},indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
