import gzip,json,hashlib,time
from axiom_gtc.r40_exact_schedule import exact_schedule
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.r38_phase_portfolio import _cost
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature
from benchmark_r40_dynamic_phase import PATH,FROZEN,_reconstruct
if __name__=='__main__':
    data=json.loads(gzip.decompress(FROZEN.read_bytes()))['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows'];out=[];refused=[]
    for x,r,e in zip(data,raw,ext):
        assert x['name']==r['name']==e['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t']);seed=tuple(v['masks']);n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed);key=x['strict'];meta=x['options'][key];m=tuple(meta['masks']);law=restore_phase(n,p,m) if tuple(sorted(seed))!=m else p;base,_=_reconstruct(n,law,key)
        assert _cost(n,base)==tuple(meta['cost'])
        if len(base)>160:refused.append(dict(name=x['name'],gates=len(base),reason='preregistered size exclusion'));continue
        t=time.perf_counter();q=exact_schedule(n,base);elapsed=time.perf_counter()-t;c=q.pop('circuit')
        assert stream_phase_signature(n,c)==stream_phase_signature(n,base)
        out.append(dict(name=x['name'],gates=len(base),r39=meta['cost'],**q,elapsed=elapsed,sha256=hashlib.sha256(repr(c).encode()).hexdigest()))
        print(x['name'],len(base),meta['cost'],q['cost'],q['solver_status'],q['solver_bound'],q['independent_optimum'],flush=True)
    (PATH/'r40/exact_schedule_receipt.json').write_text(json.dumps(dict(rows=out,size_exclusions=refused),indent=2)+'\n')
