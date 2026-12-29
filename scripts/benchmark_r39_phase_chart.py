import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r39_phase_chart import synthesize_phase_chart,_tour
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_r39_joint_flat import FROZEN,PATH
def run(row):
    x,seed=row;n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed)
    out={k:x[k] for k in ('name','wires','alpha','r34')}
    for label,key in [('tmin',x['best']),('strict',x['no_cx_depth_regression_best'])]:
        if label=='strict' and key==x['best']:out[label]=out['tmin'];continue
        m=tuple(seed if key=='baseline' else x['options'][key]);law=restore_phase(n,p,m) if key!='baseline' else p
        _tour.cache_clear();t=time.perf_counter()
        try:r=synthesize_phase_chart(n,law)
        except ValueError as e:
            out[label]=dict(status='refused',reason=str(e),baseline=x['resources'][key]);continue
        resources={k:list(o['cost']) for k,o in r['options'].items()};base=resources['r38_walk'];assert base==x['resources'][key],(x['name'],base,x['resources'][key])
        assert all(v[0]==base[0] for v in resources.values())
        chartfree=min((k for k in resources if k=='r38_walk' or k.startswith('chart0-')),key=lambda k:(resources[k][1],resources[k][2]))
        best=min(resources,key=lambda k:(resources[k][1],resources[k][2]))
        strict=min((k for k,v in resources.items() if v[2]<=base[2]),key=lambda k:(resources[k][1],resources[k][2]))
        digests={k:hashlib.sha256(repr(v['circuit']).encode()).hexdigest() for k,v in r['options'].items()}
        out[label]=dict(status='verified',r38_key=key,resources=resources,chartfree=chartfree,best=best,strict=strict,frontier=r['frontier'],sha256_circuit_repr=digests,elapsed=time.perf_counter()-t)
    return out
if __name__=='__main__':
    data=json.loads(FROZEN.read_text())['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows'];jobs=[]
    for x,r,e in zip(data,raw,ext):
        assert x['name']==r['name']==e['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t'])
        jobs.append((x,tuple(v['masks'])))
    out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,jobs)):
            out.append(r);t=r['tmin'];s=r['strict']
            def report(v):return (v['resources']['r38_walk'],v['resources'][v['chartfree']],v['resources'][v['strict']],v['strict'],round(v['elapsed'],2)) if v['status']=='verified' else (v['reason'],v['baseline'])
            print(i,r['name'],report(t),report(s),flush=True)
            (PATH/'r39/phase_chart_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),rows=out),indent=2)+'\n')
