"""Independent aggregated 70-digit probability replay of fixed/adaptive bounds."""
from collections import Counter
from decimal import Decimal as D, localcontext
from pathlib import Path
import json,sys
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.information_css_schedule import (base_layers,make_schedule,make_groups,event_signatures,
    adaptive_probe_policy,probe_observation,observation_game)
from benchmark_information_css_schedule_r10 import TRAIN,HOLD

def verify(s,events,probes,actions,table):
    # Independently identify residuals using actual CSS code public syndrome
    # and logical mask methods, not the packed joint labels for failure.
    byloc=Counter(e.location for e in events);bucket=Counter()
    for e in events:
        a=actions.get(e.history,'none')
        syn=s.code.syndrome(e.x,e.z);q=0
        if a=='X':q=syn[1]
        elif a=='Z':q=syn[0]
        elif a=='ZX':q=syn[0]|(syn[1]<<len(s.code.sz))
        rx,rz=table.get((e.history,q),(0,0))
        dx,dz=e.x^rx,e.z^rz
        failed=s.code.syndrome(dx,dz)!=(0,0) or s.code.logical_masks(dx,dz)!=(0,0)
        bucket[e.kind,byloc[e.location],a,(rx|rz).bit_count(),failed]+=1
    assert sum(bucket.values())==len(events)
    outputs=[]
    with localcontext() as ctx:
        ctx.prec=70
        for p,r in zip(HOLD,[1e-4,1e-4,5e-4,1e-4]):
            p={k:D(str(v)) for k,v in p.items()};r=D(str(r))
            def survival(schedule):
                ret=D(1)
                for k,v in schedule.counts.items():ret*=(1-p[k])**v
                return ret
            p0=survival(s);ps={'none':D(1),**{k:survival(v) for k,v in probes.items()}}
            known=p0;lower=D(0)
            for (k,domain,a,weight,failed),count in bucket.items():
                m=p0*p[k]/(1-p[k])/domain*ps[a]*(1-r)**weight*count
                known+=m
                if failed:lower+=m
            outputs.append({'lower_decimal':str(lower),'upper_decimal':str(lower+1-known),'bucket_count':len(bucket)})
    return outputs

def main(root):
    r=json.loads((root/'receipt.json').read_text());a=json.loads((root/'adaptive-receipt.json').read_text())
    c=rank_exchange_css64();layers=base_layers(c);o=r['design'][r['selected']]['orders']
    base,_=make_schedule(c,layers,o[:4]);es=event_signatures(base)
    probes={k:make_groups(c,layers,g)[0] for k,g in [('Z',[(0,o[4])]),('X',[(1,o[5])]),('ZX',[(0,o[4]),(1,o[5])])]}
    acts,table=adaptive_probe_policy(base,es,probes,TRAIN)
    fixed,_=make_schedule(c,layers,o);fs=event_signatures(fixed)
    t2={(h,0):v for h,v in observation_game(es,TRAIN,base.counts)['table'].items()}
    t3={(h,0):v for h,v in observation_game(fs,TRAIN,fixed.counts)['table'].items()}
    results={'adaptive':verify(base,es,probes,acts,table),'two':verify(base,es,{}, {},t2),
             'three':verify(fixed,fs,{}, {},t3)}
    maximum=0.
    for arm,ls in results.items():
        for i,v in enumerate(ls):
            for k in ('lower','upper'):
                err=abs(float(v[k+'_decimal'])-a['noisy_recovery_bounds'][arm][i][k]);maximum=max(maximum,err)
                assert err<1e-10
    (root/'decimal-verification.json').write_text(json.dumps({'schema':'axiom.r10.decimal-replay/v1','results':results,'max_absolute_binary64_difference':maximum},indent=2)+'\n')
    print('independent aggregation 12 profiles, max discrepancy',maximum)
if __name__=='__main__':main(Path(sys.argv[1]))
