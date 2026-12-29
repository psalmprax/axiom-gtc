import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r38_collective_phase import optimize_collective
from axiom_gtc.r38_affine_flat import optimize_flats
from axiom_gtc.r38_phase_portfolio import phase_frontier
from axiom_gtc.verified_tensor_pair_elimination import pair_eliminate
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_r38_collective_phase import ROOT,_SOURCE
PATH=ROOT/'benchmarks'
def load(n):return {x['name']:x for x in json.loads((PATH/n).read_text())['rows']}
def run(row):
    d=row['seed'];n=row['wires'];opts=row['options'];m=tuple(min(opts.values(),key=len));seed=m
    assert len(d)==row['r34']
    if row['r34']>row['alpha']:
        t=time.perf_counter();old=pair_eliminate(n,m,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2);elapsed=time.perf_counter()-t
        row['continued_old_seconds']=elapsed;opts['continued_old']=old['masks']
        t=time.perf_counter();hist=[]
        for _ in range(2):
            c=optimize_collective(n,m,max_pairs=750);f=optimize_flats(n,c['masks'],max_rounds=4);hist.append(dict(collective=c,flat=f))
            if len(f['masks'])>=len(m):break
            m=f['masks']
        row['continued_seconds']=time.perf_counter()-t;row['continued_history']=hist;opts['continued']=m
    p=tuple(('R',0,z,A.pi(1,4)) for z in d)
    f=phase_frontier(n,p,opts)
    row['frontier']=f['frontier'];row['resources']={k:v['cost'] for k,v in f['options'].items()};row['best']=min(row['resources'],key=lambda k:row['resources'][k])
    bc=row['resources']['baseline'];eligible=[k for k,v in row['resources'].items() if v[1]<=bc[1] and v[2]<=bc[2]]
    row['no_cx_depth_regression_best']=min(eligible,key=lambda k:row['resources'][k])
    row['continuation_seed_t']=len(seed);del row['seed']
    return row
if __name__=='__main__':
    source=json.loads(_SOURCE.read_text())['rows'];external=load('external_tcount_review/results/external-fixed.json');collect=load('r38_collective_phase_receipt.json');neutral=load('r38_neutral_phase_receipt.json');intrinsic=load('r38_intrinsic_projection_receipt.json')
    rows=[]
    for r in source:
        name=r['name'];choices=[r[k] for k in ('raw','projected') if r[k].get('status')=='verified'] or [external[name]['axiom_r29']]
        seed=min(choices,key=lambda x:x['t'])['masks'];opts={k:collect[name][k]['masks'] for k in ('old','new','flat')}
        if name in neutral:opts['neutral']=neutral[name]['masks']
        if name in intrinsic:opts['intrinsic']=intrinsic[name]['masks']
        rows.append(dict(name=name,wires=r['wires'],r34=r['best_t'],alpha=r['alpha_no_gadget_t'],seed=seed,options=opts))
    out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,rows)):
            out.append(r);print(i,r['name'],r['r34'],r['resources'][r['best']],r['alpha'],r['best'],r['resources'][r['no_cx_depth_regression_best']],flush=True)
            (PATH/'r38_phase_portfolio_receipt.json').write_text(json.dumps(dict(scope='same R34 seed phase law; 48 external cubic tensors; extra continuation on 21 historic deficits',rows=out),indent=2)+'\n')
