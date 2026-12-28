"""Wide full-unitary validation without allocating a dense Hilbert state."""
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
import qiskit
from qiskit import QuantumCircuit,transpile
from qiskit.quantum_info import Clifford
from qiskit_aer import AerSimulator
from axiom_gtc.affine_phase_network import phase_signature,synthesize_affine_phase,affine_phase_candidates
from axiom_gtc.commutation_frontier import frontier_candidates
from axiom_gtc.parallel_affine_stars import parallel_stars
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.rolling_pauli_frame import _depth
from benchmark_joint_observable_r22 import family,primitive,BASIS
from benchmark_reconciled_full_r26 import native_circuit

def score(q):return {'cx':int(q.count_ops().get('cx',0)),'depth':q.depth(),'gates':len(q.data)}

def external(q,seed):
    z=transpile(q,basis_gates=BASIS,optimization_level=3,qubits_initially_zero=False,seed_transpiler=seed)
    if z.layout is not None:
        if list(z.layout.initial_index_layout(filter_ancillas=True))!=list(range(q.num_qubits)) or list(z.layout.final_index_layout(filter_ancillas=True))!=list(range(q.num_qubits)):raise ValueError('unexpected permutation')
    return z

def basis_action(q,x):
    # Independent concrete bit-state evaluator; no imported GTC logic.
    a=1+0j
    for inst in q.data:
        ws=[q.find_bit(v).index for v in inst.qubits];op=inst.operation.name
        if op=='cx':c,t=ws;x^=((x>>c)&1)<<t
        elif op=='x':x^=1<<ws[0]
        elif op in ('rz','rzz'):
            parity=sum((x>>i)&1 for i in ws)&1
            a*=np.exp(1j*float(inst.operation.params[0])*(.5 if parity else -.5))
        elif op=='cp':
            if all(x>>i&1 for i in ws):a*=np.exp(1j*float(inst.operation.params[0]))
        elif op=='swap':
            c,t=ws
            if ((x>>c)^(x>>t))&1:x^=(1<<c)|(1<<t)
        else:raise ValueError('nonmonomial external gate '+op)
    return x,a

def independent_replay(q,z,n,seed):
    rng=random.Random(seed);inputs=[0,(1<<n)-1]+[1<<i for i in range(n)]+[rng.getrandbits(n) for _ in range(256)]
    # Independent sampled basis action (global phase removed).
    phase=None;err=0
    for x in inputs:
        a,b=basis_action(q,x),basis_action(z,x)
        if a[0]!=b[0]:raise ArithmeticError('external basis permutation mismatch')
        ratio=b[1]/a[1]
        if phase is None:phase=ratio
        err=max(err,abs(ratio-phase))
    if err>1e-9:raise ArithmeticError('external phase mismatch')
    return len(inputs),err

def star(n,flip):
    p=tuple(('CX',i,0) if flip else ('CX',0,i) for i in range(1,n));r=parallel_stars(n,p)
    a=native_circuit(n,p,'star_high');b=native_circuit(n,r['program'],'star_high');a=external(a,71);b=external(b,71)
    assert Clifford(a)==Clifford(b)
    return {'family':'dirty_fanin' if flip else 'dirty_fanout','wires':n,'external':score(a),'depth_route':score(b),'exact_independent_clifford':True,'certificate':r['blocks']}

def factors(n):
    p=tuple(('R',0,m<<(3*j),A.pi(1 if (m+j)%2 else -1,8)) for j in range(n//3) for m in range(1,8))
    r=synthesize_affine_phase(n,p,exact_cap=100_000);assert r['signature']==phase_signature(n,r['options']['factor_cx'])
    q=native_circuit(n,p,'star_high');b=native_circuit(n,r['options']['factor_cx'],'star_high');a=external(q,71);b=external(b,71)
    shots,err=independent_replay(q,b,n,71);shots2,err2=independent_replay(q,a,n,71)
    return {'family':'disconnected_phase_cube','wires':n,'factor_count':n//3,'external':score(a),'cx_route':score(b),'checked_inputs_each':shots,'max_projective_phase_error':max(err,err2),'exact_symbolic_signature':True}

def spin(n):
    q=family('spin_dynamics',n,128173);p=primitive(q);a=external(q,71);routes=frontier_candidates(n,p,window=96)
    # Use direct native proxy to select two candidates before external compilation.
    from axiom_gtc.reconciled_full_unitary import _proxy
    selected={min(routes,key=lambda k:_proxy(routes[k]['program'],m)) for m in ('cx','depth')}
    candidates={}
    for k in selected:
        b=external(native_circuit(n,routes[k]['program'],'star_high'),71)
        # Independent MPS echo on arbitrary random product inputs; non-dense,
        # non-universal. Each inverse echo should restore |0...0>.
        sims=[]
        for seed in (71,83):
            rng=random.Random(seed);echo=QuantumCircuit(n)
            for i in range(n):echo.ry(rng.uniform(-1,1),i);echo.rz(rng.uniform(-1,1),i)
            prep=echo.copy();echo.compose(a,inplace=True);echo.compose(b.inverse(),inplace=True);echo.compose(prep.inverse(),inplace=True);echo.save_amplitudes([0])
            sim=AerSimulator(method='matrix_product_state',matrix_product_state_truncation_threshold=1e-15,max_parallel_threads=1)
            t=time.perf_counter();res=sim.run(echo).result();amplitude=complex(res.data(0)['amplitudes'][0]);loss=abs(1-abs(amplitude)**2)
            if loss>1e-7:raise ArithmeticError('MPS echo mismatch')
            sims.append({'seed':seed,'echo_probability':abs(amplitude)**2,'seconds':time.perf_counter()-t})
        candidates[k]={**score(b),'mps_echo':sims,'pair_checks':routes[k]['order']['pair_checks'],'affine_blocks':len(routes[k]['affine_blocks'])}
    return {'family':'spin_dynamics','wires':n,'external':score(a),'candidates':candidates,'scope':'independent MPS random product echo; symbolic local rewrites; not arbitrary dense simulation'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--spin',action='store_true');a=p.parse_args();rows=[]
    for f,n in [(lambda n:star(n,False),64),(lambda n:star(n,True),64),(lambda n:star(n,False),128),(lambda n:star(n,True),128),(factors,64),(factors,128)]+([(spin,64)] if a.spin else []):
        t=time.perf_counter();v=f(n);rows.append(v);a.out.write_text(json.dumps({'qiskit':qiskit.__version__,'rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(v,round(time.perf_counter()-t,2),flush=True)
