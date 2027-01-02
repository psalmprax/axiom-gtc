import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import gzip,json,time,random,argparse
from pathlib import Path
from qiskit.quantum_info import Statevector,Pauli
from benchmark_joint_observable_r22 import Case,family,gate_program
from axiom_gtc.joint_observable_compiler import primitive_operator_cone
from axiom_gtc.certified_sliced_network import native_network,plan_network,execute_network
from axiom_gtc.factored_pauli_network import factored_network,signed_interval
from axiom_gtc.certified_pauli_recursion import certified_recursive_expectation
from axiom_gtc.certified_prefix_separator import certified_separator_expectation
from axiom_gtc.continuous_heisenberg import PhaseAngle as A, certified_trig
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--frozen',action='store_true')
parser.add_argument('--skip-tensor',action='store_true')
args=parser.parse_args()
if args.out.exists():raise FileExistsError(args.out)
def ref(n,p,obs,b):
    q=gate_program(n,p);s=Statevector.from_int(b,2**n).evolve(q);x,z=obs;label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
    return float(s.expectation_value(Pauli(label)).real)
def run(key,n,p,obs,b,reference):
    result=[]
    for factor in (() if args.frozen or args.skip_tensor else (False,True)):
        t=time.perf_counter()
        if factor:leaves,sg,nrot=factored_network(n,p,obs,basis=b)
        else:leaves=native_network(n,p,obs,basis=b,wire_aliases=True);sg=1;nrot=None
        if leaves is None or not leaves:
            v=0 if leaves is None else sg;item=dict(admitted=True,lower=v,upper=v,estimated_flops=0,peak_slots=0,slice_count=0)
        else:
            plan=plan_network(leaves,coefficient_cap=512,max_flops=10000000,optimizer_seed=8260102)
            item={k:plan[k] for k in ('admitted','estimated_flops','peak_slots','slice_count','attempts') if k in plan}
            item['plan_seconds']=time.perf_counter()-t
            if plan['admitted']:
                v=signed_interval(execute_network(leaves,plan),sg)
                item.update({k:v[k] for k in ('admitted','lower','upper','diameter')})
        item['elapsed']=time.perf_counter()-t;item['leaves']=len(leaves or ());item['rotations']=nrot
        if item['admitted']:assert item['lower']-1e-12<=reference<=item['upper']+1e-12,(key,factor,reference,item)
        result.append(item)
    if args.skip_tensor:certified_trig.cache_clear()
    t=time.perf_counter()
    rec=certified_recursive_expectation(n,p,obs,basis=b,coefficient_cap=512,max_flops=10_000_000)
    rec['elapsed']=time.perf_counter()-t
    if rec['admitted']:assert rec['lower']-1e-12<=reference<=rec['upper']+1e-12,(key,rec,reference)
    certified_trig.cache_clear();t=time.perf_counter()
    sep=certified_separator_expectation(n,p,obs,basis=b,coefficient_cap=512,max_flops=10_000_000)
    sep['elapsed']=time.perf_counter()-t
    if sep['admitted']:assert sep['lower']-1e-12<=reference<=sep['upper']+1e-12,(key,sep,reference)
    row=dict(key=key,wires=n,reference=reference,recursion=rec,separator=sep)
    if result:row.update(incumbent=result[0],factored=result[1])
    with args.out.open('a') as f:f.write(json.dumps(row)+'\n')
    print(key,[(r['admitted'],r.get('estimated_flops'),round(r['elapsed'],3)) for r in result+[rec,sep]],flush=True)
if args.frozen:
    f=json.load(gzip.open(Path(__file__).resolve().parents[1]/'benchmarks/joint_observable_r22/validation.json.gz','rt'))['cases']
    o=f[22];c=Case(family(o['family'],o['input_wires'],o['seed']),tuple(map(tuple,o['observables'])),o['seed'],line=o['line'])
    for j in range(6):
        cone=primitive_operator_cone(c.n,c.primitive,[c.obs[j]])['program'];_,refs,_=c.references((j,))
        run(f'frozen-22-{j}',c.n,cone,c.obs[j],0,float(refs[0]))
else:
    rng=random.Random(27010411)
    for n in (8,10,12):
        for j in range(3):
            p=[]
            for layer in range(4):
                for q in range(n):
                    p.append(('R',1<<q,1<<q,A.pi(rng.randrange(1,8),16)))
                    p.append(('R',0,1<<q,A.pi(rng.randrange(1,8),16)))
            for i in range(n//2+j*2):
                # Variable-weight noncommuting Pauli rotations and Cliffords.
                ws=rng.sample(range(n),rng.randrange(2,min(n,4)+1));x=z=0
                for q in ws:
                    label=rng.choice('XYZ')
                    if label in 'XY':x|=1<<q
                    if label in 'YZ':z|=1<<q
                p.append(('R',x,z,A.pi(rng.randrange(1,8),16)))
                a,b=rng.sample(range(n),2);p.append(('CX',a,b));p.append(('H',b))
            obs=(rng.randrange(1<<n),rng.randrange(1<<n))
            if obs==(0,0):obs=(1,1)
            b=rng.randrange(1<<n)
            run(f'fresh-{n}-{j}',n,p,obs,b,ref(n,p,obs,b))
