"""Forward/reverse commutation scheduling on exact frozen and fresh inputs."""
import gzip,json,hashlib,time,random
from fractions import Fraction
from axiom_gtc.r40_commute_phase import optimize_commutation
from axiom_gtc.r40_dynamic_phase import synthesize_dynamic_phase
from axiom_gtc.r39_phase_chart import synthesize_phase_chart,synthesize_continuous_chart,_continuous_cost
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.r38_phase_portfolio import _cost
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_r40_dynamic_phase import PATH,FROZEN,_reconstruct

def bench(n,law,base,chart,continuous=False,run_dynamic=True):
    bc=(_continuous_cost if continuous else _cost)(n,base)
    t=time.perf_counter();r=optimize_commutation(n,base,continuous=continuous,bidirectional=True)
    opt={'r39':dict(cost=list(bc),digest=hashlib.sha256(repr(base).encode()).hexdigest())}
    for k,v in r['options'].items():
        opt['r39-'+k]=dict(cost=list(v['cost']),digest=hashlib.sha256(repr(v['circuit']).encode()).hexdigest())
    if run_dynamic:
        d=synthesize_dynamic_phase(n,law,baseline=base,seed_chart=chart,continuous=continuous)
        if d['circuit']!=base:
            v=optimize_commutation(n,d['circuit'],continuous=continuous,bidirectional=True)
            for k,o in v['options'].items():opt['dynamic-'+k]=dict(cost=list(o['cost']),digest=hashlib.sha256(repr(o['circuit']).encode()).hexdigest())
    chosen=min((k for k,o in opt.items() if all(a<=b for a,b in zip(o['cost'],bc))),key=lambda k:opt[k]['cost'])
    return dict(r39=list(bc),options=opt,chosen=chosen,cost=opt[chosen]['cost'],elapsed=time.perf_counter()-t)

def fresh_law(n,seed,structured,continuous):
    rng=random.Random(seed);rows=[1<<i for i in range(n)]
    if structured:
        for _ in range(3*n):c,t=rng.sample(range(n),2);rows[t]^=rows[c]
    coeff={};count=min(4*n,120)
    while len(coeff)<count:
        if structured:
            m=0
            for i in rng.sample(range(n),rng.randint(1,min(4,n))):m^=rows[i]
        else:m=rng.randrange(1,1<<n)
        coeff[m]=A(Fraction(rng.randrange(1,19),31),Fraction(rng.randrange(-17,18),29)) if continuous else A.pi(rng.randrange(1,8),4)
    law=tuple(('R',0,m,a) for m,a in sorted(coeff.items()));fn=synthesize_continuous_chart if continuous else synthesize_phase_chart
    r=fn(n,law);bc=r['options']['r38_walk']['cost'];k=min((a for a,v in r['options'].items() if all(x<=y for x,y in zip(v['cost'],bc))),key=lambda a:r['options'][a]['cost'])
    base,chart=_reconstruct(n,law,k,continuous);assert base==r['options'][k]['circuit']
    return law,base,chart
if __name__=='__main__':
    data=json.loads(gzip.decompress(FROZEN.read_bytes()))['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows']
    prior=json.loads((PATH/'r40/dynamic_phase_receipt.json').read_text())['rows'];out=[]
    for i,(x,r,e,d) in enumerate(zip(data,raw,ext,prior)):
        assert x['name']==r['name']==e['name']==d['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t']);seed=tuple(v['masks']);n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed)
        key=x['strict'];meta=x['options'][key];m=tuple(meta['masks']);law=restore_phase(n,p,m) if tuple(sorted(seed))!=m else p;base,chart=_reconstruct(n,law,key)
        assert _cost(n,base)==tuple(meta['cost']);assert hashlib.sha256(repr(base).encode()).hexdigest()==meta['sha256_circuit_repr']
        b=bench(n,law,base,chart,run_dynamic=d['selected']!='r39');out.append(dict(name=x['name'],**b));print(i,x['name'],b['r39'],b['cost'],b['chosen'],round(b['elapsed'],2),flush=True)
    (PATH/'r40/bidirectional_phase_receipt.json').write_text(json.dumps(dict(rows=out),indent=2)+'\n')
    out=[]
    for structured in (True,False):
        for n in (8,16,32):
            for continuous in (False,True):
                seed=400101+100*structured+10*n+continuous;p,b,c=fresh_law(n,seed,structured,continuous)
                r=bench(n,p,b,c,continuous);out.append(dict(n=n,seed=seed,structured=structured,continuous=continuous,**r));print('fresh',n,seed,r['r39'],r['cost'],r['chosen'],flush=True)
    (PATH/'r40/bidirectional_fresh_receipt.json').write_text(json.dumps(dict(rows=out),indent=2)+'\n')
