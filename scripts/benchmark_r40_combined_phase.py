"""R40 exact span / dynamic / commutation portfolio against R39."""
import gzip,json,hashlib,time,argparse
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r40_flat_span import optimize_flat_span
from axiom_gtc.r39_joint_flat import optimize_joint_flats
from axiom_gtc.verified_tensor_pair_elimination import pair_eliminate,restore_phase
from axiom_gtc.r40_dynamic_phase import synthesize_dynamic_phase
from axiom_gtc.r40_commute_phase import optimize_commutation
from axiom_gtc.r39_phase_chart import synthesize_phase_chart,_chart_candidates
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature,fast_phase_certificate
from axiom_gtc.r38_phase_portfolio import _cost
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_r40_dynamic_phase import PATH,FROZEN,_reconstruct,fresh
def run(job):
    x,seed=job;n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed);key=x['strict'];meta=x['options'][key];m=tuple(meta['masks'])
    law=restore_phase(n,p,m) if tuple(sorted(seed))!=m else p
    base,chart=_reconstruct(n,law,key);bc=_cost(n,base);assert bc==tuple(meta['cost']);assert hashlib.sha256(repr(base).encode()).hexdigest()==meta['sha256_circuit_repr']
    canonical=fast_phase_certificate(stream_phase_signature(n,law));t=time.perf_counter();routes={}
    for k,f in [('old',lambda:pair_eliminate(n,m,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2)),('joint',lambda:optimize_joint_flats(n,m)),('span',lambda:optimize_flat_span(n,m))]:
        a=time.perf_counter();v=f();routes[k]=dict(**v,elapsed=time.perf_counter()-a)
    options={'r39':dict(cost=list(bc),masks=m,sha256=meta['sha256_circuit_repr'])};seen={m}
    def add(name,circuit,masks):
        if fast_phase_certificate(stream_phase_signature(n,circuit))!=canonical:raise ArithmeticError('full phase law')
        cost=_cost(n,circuit)
        options[name]=dict(cost=list(cost),masks=masks,sha256=hashlib.sha256(repr(circuit).encode()).hexdigest())
    # Same phase law: direct R39 and dynamically routed circuit, then exact commutation.
    d=synthesize_dynamic_phase(n,law,baseline=base,seed_chart=chart);add('dynamic',d['circuit'],m)
    for k,c in [('r39',base),('dynamic',d['circuit'])]:
        if k=='dynamic' and c==base:continue
        z=optimize_commutation(n,c);add(k+'-schedule',z['circuit'],m)
    # New parity laws: select best chart, dynamic and commutation under the same frozen caps.
    for name,v in routes.items():
        masks=tuple(v['masks'])
        if masks in seen:continue
        seen.add(masks);law2=restore_phase(n,law,masks)
        r=synthesize_phase_chart(n,law2);best=min(r['options'],key=lambda k:r['options'][k]['cost'])
        c=r['options'][best]['circuit'];chart2=()
        if best.startswith('chart'):
            import re
            from axiom_gtc.intrinsic_phase_rank import _coefficients
            nsteps=int(re.match(r'chart(\d+)',best)[1]);cf=_coefficients(stream_phase_signature(n,law2).phases)
            chart2=next(a for a,b in [((),cf)]+list(_chart_candidates(n,cf,64)) if len(a)==nsteps)
        add(name+'-chart',c,masks)
        d2=synthesize_dynamic_phase(n,law2,baseline=c,seed_chart=chart2);add(name+'-dynamic',d2['circuit'],masks)
        for k,cc in [('chart',c),('dynamic',d2['circuit'])]:
            if k=='dynamic' and cc==c:continue
            z=optimize_commutation(n,cc);add(name+'-'+k+'-schedule',z['circuit'],masks)
    strict=min((k for k,o in options.items() if all(a<=b for a,b in zip(o['cost'],bc))),key=lambda k:options[k]['cost'])
    best=min(options,key=lambda k:options[k]['cost'])
    return dict(name=x['name'],wires=n,alpha=x['alpha'],r39=list(bc),routes=routes,options=options,strict=strict,best=best,elapsed=time.perf_counter()-t)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--start',type=int,default=0);ap.add_argument('--output',default='combined_phase_receipt.json');a=ap.parse_args()
    data=json.loads(gzip.decompress(FROZEN.read_bytes()))['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows'];jobs=[]
    for x,r,e in zip(data,raw,ext):
        assert x['name']==r['name']==e['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t'])
        jobs.append((x,tuple(v['masks'])))
    out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,jobs[a.start:]),a.start):
            out.append(r);print(i,r['name'],r['r39'],r['options'][r['strict']]['cost'],r['options'][r['best']]['cost'],r['strict'],[r['routes'][k]['t'] for k in ('old','joint','span')],round(r['elapsed'],2),flush=True)
            (PATH/'r40'/a.output).write_text(json.dumps(dict(input_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),rows=out),indent=2)+'\n')
