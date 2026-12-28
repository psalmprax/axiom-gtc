"""Independent coherent replay on non-diagonal, noncommuting Clifford+T
circuits with hidden intrinsic phase laws. R29 and PyZX controls.
"""
import argparse,json,random,time,signal
from pathlib import Path
import numpy as np
import pyzx
from qiskit import qasm2
from qiskit.quantum_info import Statevector
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.rolling_pauli_frame import _apply
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.intrinsic_symplectic_r30 import intrinsic_affine_candidates,intrinsic_symplectic_candidates
from axiom_gtc.modular_symplectic import modular_symplectic_candidates
from axiom_gtc.modular_phase_geometry import modular_phase_candidates
from axiom_gtc.clifford_phase_closure import closure_candidates
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates
from benchmark_intrinsic_rank_r30 import generate
from benchmark_modular_t_r29 import ct,score
from benchmark_full_unitary_r23 import aligned_error


def build(n,r,kind,seed):
    rng=random.Random(seed);out=[]
    for layer in range(2):
        d,p,t,b=generate(n,r,kind,seed+layer*1231);chart=[]
        for _ in range(n*2):
            op=rng.choice(('H','S','CX'))
            chart.append((op,*rng.sample(range(n),2)) if op=='CX' else (op,rng.randrange(n)))
        for m,k in d.items():
            a=_apply(Pauli(0,m),chart);sign=-1 if (a.p-(a.x&a.z).bit_count())&3==2 else 1
            out.append(('R',a.x,a.z,A.pi(sign*k,4)))
        # Noncommuting inter-layer transformations, not one diagonal block.
        out.extend(chart[:n]);out.append(('R',1<<rng.randrange(n),0,A.pi(1,4)));out.extend(t[:2])
    return tuple(out)

def run(n,r,kind,seed):
    p=build(n,r,kind,seed);q=ct(n,p);rng=np.random.default_rng(seed);v=np.zeros(1<<n,complex);v[0]=1;inputs=[v]
    for _ in range(3):
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);inputs.append(v)
    refs=[Statevector(a).evolve(q).data for a in inputs];old={};new={};external={};refused=[]
    def add(k,c,d,certs=0):
        err=max(aligned_error(b,Statevector(a).evolve(c).data) for a,b in zip(inputs,refs))
        if err>1e-8:refused.append({'route':k,'error':float(err)});return
        d[k]={**score(c),'max_error':float(err),'checks':len(inputs),'certificates':certs}
    add('original',q,old)
    # Hold the R29 exact full-unitary design and declared window controls.
    opts=reconciled_full_unitary_candidates(n,p,windows=(24,64,0));opts.update(closure_candidates(n,p,windows=(24,64,0)));opts.update(modular_phase_candidates(n,p,move_cap=20000));opts.update(modular_symplectic_candidates(n,p,windows=(64,0)))
    for k,v in opts.items():add(k,ct(n,v['program']),old)
    routes=intrinsic_affine_candidates(n,p);routes.update(intrinsic_symplectic_candidates(n,p,windows=(64,0)))
    for k,v in routes.items():add(k,ct(n,v['program']),new,len(v['certificates']))
    for k,fn in [('pyzx_phase_block',pyzx.optimize.phase_block_optimize),('pyzx_full_optimize',pyzx.optimize.full_optimize)]:
        try:
            signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('15s budget')));signal.alarm(15);z=pyzx.Circuit.from_qasm(qasm2.dumps(q));z=fn(z).to_basic_gates();add(k,qasm2.loads(z.to_qasm()),external)
        except Exception as e:refused.append({'route':k,'error':type(e).__name__+': '+str(e)[:200]})
        finally:signal.alarm(0)
    result={'wires':n,'latent_rank':r,'kind':kind,'seed':seed,'r29':old,'r30':new,'external':external,'refused':refused}
    for m in ('t','cx','depth'):
        a=min(old.values(),key=lambda z:z[m]);b=min([*old.values(),*new.values()],key=lambda z:z[m]);e=min(external.values(),key=lambda z:z[m]) if external else None;result[m]={'R29':a[m],'R30':b[m],'external':e[m] if e else None}
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--limit',type=int,default=7);a=ap.parse_args();rows=[]
    panel=[(6,4,'tight'),(6,5,'coset'),(8,4,'tight'),(8,5,'coset'),(8,7,'plus_one'),(10,6,'coset'),(10,8,'plus_one'),(12,9,'tight')]
    for i,(n,r,k) in enumerate(panel[:a.limit]):
        t=time.perf_counter();v=run(n,r,k,918271+137*i);rows.append(v);a.out.write_text(json.dumps({'scope':'full-unitary independent four coherent-state inputs; not unrestricted T optimality','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(n,r,k,v['t'],v['cx'],v['depth'],v['refused'],round(time.perf_counter()-t,2),flush=True)
