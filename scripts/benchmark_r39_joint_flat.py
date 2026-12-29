import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r39_joint_flat import optimize_joint_flats
from axiom_gtc.r38_affine_flat import optimize_flats
from axiom_gtc.verified_tensor_pair_elimination import pair_eliminate,restore_phase
from axiom_gtc.r38_phase_portfolio import phase_frontier
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
ROOT=Path(__file__).resolve().parents[1];PATH=ROOT/'benchmarks';FROZEN=PATH/'r38_phase_portfolio_receipt.json'
def run(row):
    x,seed=row;n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed)
    out={k:x[k] for k in ('name','wires','alpha','r34')}
    for label,key in [('tmin',x['best']),('strict',x['no_cx_depth_regression_best'])]:
        if label=='strict' and key==x['best']:out[label]=out['tmin'];continue
        m=tuple(seed if key=='baseline' else x['options'][key]);law=restore_phase(n,p,m) if key!='baseline' else p
        res={}
        for name,f in [('old',lambda:pair_eliminate(n,m,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2)),('flat',lambda:optimize_flats(n,m)),('joint',lambda:optimize_joint_flats(n,m))]:
            t=time.perf_counter();v=f();res[name]=dict(**v,elapsed=time.perf_counter()-t)
        r=phase_frontier(n,law,{k:v['masks'] for k,v in res.items()})
        resources={k:list(v['cost']) for k,v in r['options'].items()};base=resources['baseline'];assert base==x['resources'][key],(x['name'],base,x['resources'][key])
        best=min(resources,key=lambda k:resources[k]);strict=min((k for k,v in resources.items() if v[1]<=base[1] and v[2]<=base[2]),key=lambda k:resources[k])
        out[label]=dict(r38_key=key,r38_masks=m,routes=res,resources=resources,best=best,strict=strict,frontier=r['frontier'])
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
            print(i,r['name'],t['resources']['baseline'],[t['routes'][k]['t'] for k in ('old','flat','joint')],t['resources'][t['best']],s['resources'][s['strict']],flush=True)
            (PATH/'r39/phase_joint_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),rows=out),indent=2)+'\n')
