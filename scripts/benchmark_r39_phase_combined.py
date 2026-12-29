"""Combine independently proven parity and chart routes under frozen strict limits."""
import json,time,hashlib,gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r39_phase_chart import synthesize_phase_chart,_tour
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_r39_joint_flat import FROZEN,PATH
def run(job):
    x,j,seed=job;n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed);options={};seen=set();t=time.perf_counter()
    # Full phase law anchored to R34 seed. All options must preserve its signature.
    for label in ('strict','tmin'):
        d=j[label]
        for name,m in [('r38',d['r38_masks'])]+[(k,v['masks']) for k,v in d['routes'].items()]:
            m=tuple(sorted(m))
            if m in seen:continue
            seen.add(m);law=restore_phase(n,p,m) if m!=tuple(sorted(seed)) else p
            _tour.cache_clear();r=synthesize_phase_chart(n,law)
            for k,v in r['options'].items():
                opt=f'{label}-{name}-{k}';options[opt]=dict(cost=list(v['cost']),masks=m,sha256_circuit_repr=hashlib.sha256(repr(v['circuit']).encode()).hexdigest())
    # Explicit frozen strict fallback is guaranteed available even if an equivalent
    # alternate restoration chose different even coefficients than the old route.
    b=x['resources'][x['no_cx_depth_regression_best']]
    assert any(v['cost']==b for v in options.values()),(x['name'],b)
    eligible=[k for k,v in options.items() if v['cost'][1]<=b[1] and v['cost'][2]<=b[2]]
    best=min(options,key=lambda k:options[k]['cost']);strict=min(eligible,key=lambda k:options[k]['cost'])
    return dict(name=x['name'],wires=n,alpha=x['alpha'],r38_strict=b,r38_tmin=x['resources'][x['best']],best=best,strict=strict,options=options,elapsed=time.perf_counter()-t)
if __name__=='__main__':
    data=json.loads(FROZEN.read_text())['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows'];jointpath=PATH/'r39/phase_joint_receipt.json';joint=json.loads(jointpath.read_bytes() if jointpath.exists() else gzip.decompress(jointpath.with_suffix('.json.gz').read_bytes()))['rows'];assert len(joint)==48
    jobs=[]
    for x,r,e,j in zip(data,raw,ext,joint):
        assert x['name']==r['name']==e['name']==j['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t'])
        jobs.append((x,j,tuple(v['masks'])))
    out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,jobs)):
            out.append(r);print(i,r['name'],r['r38_strict'],r['options'][r['strict']]['cost'],r['options'][r['best']]['cost'],r['strict'],flush=True)
            (PATH/'r39/phase_combined_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),rows=out),indent=2)+'\n')
