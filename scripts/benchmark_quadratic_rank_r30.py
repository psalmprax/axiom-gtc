"""Re-evaluate the exact same intrinsic-rank panel after even quadratic
factorization; retain previously measured R29/PyZX controls, and check all
new outputs with independent bit-sliced concrete evaluation."""
import argparse,json,time
from pathlib import Path
from axiom_gtc.intrinsic_phase_rank import intrinsic_phase_synthesis
from axiom_gtc.pauli_subspace_compiler import diagonal_walk
from benchmark_intrinsic_rank_r30 import generate,native_rows,batched_action,measured_score
import random


def run(row):
    n=row['wires'];r=row['latent_rank_requested'];kind=row['kind'];seed=row['seed'];d,p,terminal,b=generate(n,r,kind,seed);orig=p+terminal
    rr=random.Random(seed+1);inputs=[0,(1<<n)-1]+[1<<i for i in range(n)]+[rr.getrandbits(n) for _ in range(200)]
    if n<=8:inputs+=list(range(1<<n))
    target=batched_action(n,native_rows(orig),inputs)
    # Independently re-check native count accounting against previously
    # measured Qiskit-based control on exactly the same circuit.
    assert measured_score(n,orig)==row['r29']['literal']
    assert measured_score(n,diagonal_walk(p)+terminal)==row['r29']['R23_diagonal_walk']
    t=time.perf_counter();new=intrinsic_phase_synthesis(n,orig,peel_cap=128);secs=time.perf_counter()-t;opts={}
    if new['admitted']:
        for k,v in new['options'].items():assert batched_action(n,native_rows(v),inputs)==target;opts[k]=measured_score(n,v)
    out={**row,'intrinsic':{k:v for k,v in new.items() if k not in ('options','basis','physical_support')},'r30_pre_quadratic':row['r30'],'r30':opts,'synthesis_seconds':secs}
    for m in ('t','cx','depth'):
        out['metrics'][m]['R30_intrinsic']=min((v[m] for v in opts.values()),default=None);out['metrics'][m]['R30']=min(row['metrics'][m]['R29'],out['metrics'][m]['R30_intrinsic']) if opts else row['metrics'][m]['R29']
    if new['admitted']:assert out['metrics']['t']['R30_intrinsic']==new['optimal_t']
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
    for r in json.loads(a.input.read_text())['rows']:
        t=time.perf_counter();v=run(r);rows.append(v);a.out.write_text(json.dumps({'scope':'same fixed panel with quadratic even-component extension; independent batched basis/phase checks','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(v['wires'],v['kind'],v['metrics'],v['intrinsic'].get('physical_quadratic_rank'),round(time.perf_counter()-t,2),flush=True)
