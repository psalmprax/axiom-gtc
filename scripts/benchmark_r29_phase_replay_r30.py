"""Frozen 24 R29 phase cases: independently recover each certified minimum
and measure R30 candidate resources against the archived R29/PyZX controls."""
import argparse,gzip,json,random,time
from pathlib import Path
import numpy as np
from qiskit.quantum_info import Operator
from axiom_gtc.intrinsic_phase_rank import intrinsic_phase_synthesis
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_modular_t_r29 import ct,score
ROOT=Path(__file__).resolve().parents[1]

def program(n,seed,kind):
    rng=random.Random(seed)
    if kind=='dense':p=tuple(('R',0,m,A.pi(rng.randrange(8),4)) for m in range(1,1<<n))
    elif kind=='sparse':p=tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,1<<n),min(2*n+3,(1<<n)-1)))
    else:
        basis=[1<<i for i in range(n)]
        for _ in range(3*n):
            a,b=rng.sample(range(n),2);basis[b]^=basis[a]
        span=[0]
        for b in basis[:4]:span += [x^b for x in span]
        p=tuple(('R',0,m,A.pi(1,4)) for m in span[1:])+tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,1<<n),n))
    return p+tuple(('CX',*rng.sample(range(n),2)) for _ in range(n))+(('X',rng.randrange(n)),)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
    data=json.load(gzip.open(ROOT/'benchmarks/topological_modular_r29/phase.json.gz','rt'))['rows']
    for r in data:
        t=time.perf_counter();n=r['wires'];p=program(n,r['seed'],r['kind']);res=intrinsic_phase_synthesis(n,p);assert res['admitted'] and res['optimal_t']==r['exact']['optimal_t'];u=Operator(ct(n,p)).data;opts={}
        for k,v in res['options'].items():
            c=ct(n,v);b=Operator(c).data;phase=np.vdot(u,b)/len(u);err=float(np.max(np.abs(b-phase*u)));assert err<1e-8;opts[k]={**score(c),'matrix_error':err}
        row={'wires':n,'seed':r['seed'],'kind':r['kind'],'rank':res['rank_lower_bound'],'method':res['method'],'old_exact_t':r['exact']['optimal_t'],'new_exact_t':res['optimal_t'],'r30_routes':opts,'metrics':{m:{'R29':r[m]['r29'],'R30':min(r[m]['r29'],min(v[m] for v in opts.values())),'external':r[m]['external']} for m in ('t','cx','depth')}};rows.append(row);a.out.write_text(json.dumps({'scope':'exact archived R29 phase panel replay','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(n,r['kind'],res['method'],row['metrics'],round(time.perf_counter()-t,2),flush=True)
