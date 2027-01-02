import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import gzip,json,time,random,sys,argparse
from pathlib import Path
from collections import Counter
import numpy as np
from qiskit.quantum_info import Statevector,Pauli
from benchmark_joint_observable_r22 import Case,family,gate_program
from axiom_gtc.joint_observable_compiler import primitive_operator_cone
from axiom_gtc.certified_sliced_network import native_network,plan_network,execute_network
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
parser=argparse.ArgumentParser()
parser.add_argument('--dense-holdout',action='store_true')
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
if args.out.exists():raise FileExistsError(args.out)
def ref(n,p,obs,b):
    q=gate_program(n,p);s=Statevector.from_int(b,2**n).evolve(q);x,z=obs;label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
    return float(s.expectation_value(Pauli(label)).real)
def run(key,n,p,obs,b,reference):
    result=[]
    for alias in (False,True):
        t=time.perf_counter();leaves=native_network(n,p,obs,basis=b,wire_aliases=alias)
        if leaves is None or not leaves:
            v=0 if leaves is None else 1;item=dict(admitted=True,lower=v,upper=v,estimated_flops=0,peak_slots=0,slice_count=0)
        else:
            plan=plan_network(leaves,coefficient_cap=512,max_flops=10_000_000,optimizer_seed=8260102)
            item={k:plan[k] for k in ('admitted','estimated_flops','peak_slots','slice_count','attempts') if k in plan}
            item['plan_seconds']=time.perf_counter()-t
            if plan['admitted']:
                v=execute_network(leaves,plan)
                item.update({k:v[k] for k in ('admitted','lower','upper','diameter')})
        item['elapsed']=time.perf_counter()-t
        if item['admitted']:
            assert item['lower']-1e-12<=reference<=item['upper']+1e-12,(key,alias,reference,item)
        result.append(item)
    row=dict(key=key,wires=n,reference=reference,incumbent=result[0],challenger=result[1])
    with args.out.open('a') as f:f.write(json.dumps(row)+'\n')
    print(key,[(r['admitted'],r.get('estimated_flops'),r.get('peak_slots'),round(r['elapsed'],3)) for r in result],flush=True)
if args.dense_holdout:
    rng=random.Random(12860103)
    for n in (3,4,5):
        for j in range(4):
            p=[]
            for i in range(2*n):
                a,c=rng.sample(range(n),2)
                for q in (a,c):
                    p.extend([('R',1<<q,0,A.pi(rng.randrange(1,8),16)),
                              ('R',1<<q,1<<q,A.pi(rng.randrange(1,8),16)),
                              ('R',0,1<<q,A.pi(rng.randrange(1,8),16))])
                p.extend([('CX',a,c),('SWAP',a,c)])
            obs=(rng.randrange(1<<n),rng.randrange(1<<n))
            if obs==(0,0):obs=(1,1)
            b=rng.randrange(1<<n)
            run(f'dense-holdout-{n}-{j}',n,p,obs,b,ref(n,p,obs,b))
    sys.exit(0)
rng=random.Random(8260102)
for n in (4,6,8):
    for j in range(4):
        p=[]
        for i in range(2*n):
            a,c=rng.sample(range(n),2)
            p.extend([('H',a),('CX',a,c),('R',1<<c,0,A.pi(1+j,8)),('CZ',a,c),('SWAP',a,c)])
        obs=(rng.randrange(1<<n),rng.randrange(1<<n));b=rng.randrange(1<<n)
        run(f'fresh-{n}-{j}',n,p,obs,b,ref(n,p,obs,b))
f=json.load(gzip.open(Path(__file__).resolve().parents[1]/'benchmarks/joint_observable_r22/validation.json.gz','rt'))['cases']
for i,j in [(23,5)]+[(22,k) for k in range(6)]:
    o=f[i];c=Case(family(o['family'],o['input_wires'],o['seed']),tuple(map(tuple,o['observables'])),o['seed'],line=o['line']);cone=primitive_operator_cone(c.n,c.primitive,[c.obs[j]])['program'];_,refs,_=c.references((j,))
    run(f'frozen-{i}-{j}',c.n,cone,c.obs[j],0,float(refs[0]))
