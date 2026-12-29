import gzip,json,re,hashlib,time,random
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r40_dynamic_phase import synthesize_dynamic_phase
from axiom_gtc.r39_phase_chart import _chart_candidates,_emit,_groups,synthesize_phase_chart,synthesize_continuous_chart
from axiom_gtc.r38_phase_portfolio import _cost
from axiom_gtc.r39_phase_chart import _continuous_cost
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature,_coefficients
from axiom_gtc.pauli_subspace_compiler import diagonal_walk
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
ROOT=Path(__file__).resolve().parents[1];PATH=ROOT/'benchmarks';FROZEN=PATH/'r39/phase_combined_receipt.json.gz'
def _reconstruct(n,law,key,continuous=False):
    sig=stream_phase_signature(n,law);coeff=dict(sig.phases) if continuous else _coefficients(sig.phases)
    if key.endswith('r38_walk'):
        return diagonal_walk(tuple(('R',0,m,a if continuous else A.pi(a,4)) for m,a in sorted(coeff.items()))),()
    q=re.search(r'chart(\d+)-(coverage|reverse|weight)-([01])$',key);assert q
    l=int(q[1]);chart,c=next((chart,c) for chart,c in [((),coeff)]+list(_chart_candidates(n,coeff,64)) if len(chart)==l)
    return chart+_emit(c,_groups(c,q[2]),q[3]=='1')+chart[::-1],chart
def run(row):
    x,seed=row;n=x['wires'];p=tuple(('R',0,m,A.pi(1,4)) for m in seed);key=x['strict'];meta=x['options'][key];m=tuple(meta['masks'])
    law=restore_phase(n,p,m) if tuple(sorted(seed))!=m else p
    base,chart=_reconstruct(n,law,key);assert _cost(n,base)==tuple(meta['cost']);assert hashlib.sha256(repr(base).encode()).hexdigest()==meta['sha256_circuit_repr']
    t=time.perf_counter();r=synthesize_dynamic_phase(n,law,baseline=base,seed_chart=chart);elapsed=time.perf_counter()-t
    assert stream_phase_signature(n,r['circuit'])==stream_phase_signature(n,base)
    return dict(name=x['name'],wires=n,r39=meta['cost'],selected=r['selected'],cost=list(r['cost']),options={k:list(o['cost']) for k,o in r['options'].items()},seed_length=len(chart),circuit_sha256=hashlib.sha256(repr(r['circuit']).encode()).hexdigest(),elapsed=elapsed)
def fresh(n,seed,structured,continuous):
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
    law=tuple(('R',0,m,a) for m,a in sorted(coeff.items()))
    costfn=_continuous_cost if continuous else _cost;fn=synthesize_continuous_chart if continuous else synthesize_phase_chart
    r=fn(n,law);bc=r['options']['r38_walk']['cost'];k=min((a for a,v in r['options'].items() if all(x<=y for x,y in zip(v['cost'],bc))),key=lambda a:r['options'][a]['cost'])
    base,chart=_reconstruct(n,law,k,continuous);assert base==r['options'][k]['circuit']
    t=time.perf_counter();r=synthesize_dynamic_phase(n,law,baseline=base,seed_chart=chart,continuous=continuous)
    assert stream_phase_signature(n,r['circuit'])==stream_phase_signature(n,base)
    return dict(n=n,seed=seed,structured=structured,continuous=continuous,r39=list(costfn(n,base)),selected=r['selected'],cost=list(r['cost']),law_sha256=hashlib.sha256(repr(law).encode()).hexdigest(),elapsed=time.perf_counter()-t)
if __name__=='__main__':
    data=json.loads(gzip.decompress(FROZEN.read_bytes()))['rows'];raw=json.loads((PATH/'external_tcount_review/results/pair.json').read_text())['rows'];ext=json.loads((PATH/'external_tcount_review/results/external-fixed.json').read_text())['rows'];jobs=[]
    for x,r,e in zip(data,raw,ext):
        assert x['name']==r['name']==e['name']
        v=min([r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [e['axiom_r29']],key=lambda v:v['t'])
        jobs.append((x,tuple(v['masks'])))
    out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,jobs)):
            out.append(r);print(i,r['name'],r['r39'],r['cost'],r['selected'],round(r['elapsed'],2),flush=True)
            (PATH/'r40/dynamic_phase_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),rows=out),indent=2)+'\n')
    out=[]
    for structured in (True,False):
        for n in (8,16,32):
            for continuous in (False,True):
                seed=400101+100*structured+10*n+continuous;r=fresh(n,seed,structured,continuous);out.append(r);print('fresh',r,flush=True)
    (PATH/'r40/dynamic_fresh_receipt.json').write_text(json.dumps(dict(rows=out),indent=2)+'\n')
