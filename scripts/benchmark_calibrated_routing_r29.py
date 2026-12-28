"""Fresh heldout small-circuit density-matrix validation of synthetic edge-
weighted placement. The optimizer sees calibration weights, never measured
fidelities. A shifted calibration is an independent robustness control.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
from qiskit import qasm2,QuantumCircuit,transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error,amplitude_damping_error
from benchmark_topological_r29 import evaluate,circuit_for,edges_for,physical_score
from benchmark_dynamic_routing_r29 import run
from benchmark_joint_observable_r22 import primitive,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_full_unitary_r23 import aligned_error,permute
from benchmark_affine_noise_r28 import with_idles
from axiom_gtc.full_unitary_r28 import full_unitary_r28_candidates


def reproduce(row,key):
    n=row['wires'];seed=row['seed'];q=circuit_for(row['family'],n,seed);n=q.num_qubits;p=primitive(q);edges=edges_for(n,row['topology']);coupling=CouplingMap([list(e) for a,b in edges for e in ((a,b),(b,a))])
    if key.startswith('external_'):
        src,rs=key.rsplit('_',1);rs=int(rs);style=src[len('external_'):];c=q if style=='original' else native_circuit(n,p,style)
    else:
        src,style=key.rsplit('__',1);rs=seed
        if style.rsplit('_',1)[-1].isdigit():style,rs=style.rsplit('_',1);rs=int(rs)
        prog=full_unitary_r28_candidates(n,p,include_geometry=False,exact_cap=0)[src]['program'];c=native_circuit(n,prog,style)
    z=transpile(c,basis_gates=BASIS,coupling_map=coupling,initial_layout=list(range(n)),layout_method='trivial',routing_method='sabre',optimization_level=3,qubits_initially_zero=False,seed_transpiler=rs)
    initial=list(z.layout.initial_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));final=list(z.layout.final_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));assert initial==list(range(n));return z,final


def fidelity(c,layout,initial,target,model):
    z,idle=with_idles(c);n=c.num_qubits;target=permute(target,layout);run=QuantumCircuit(n);run.set_density_matrix(np.outer(initial,initial.conj()));run.compose(z,inplace=True);run.save_density_matrix();dm=np.array(AerSimulator(method='density_matrix',noise_model=model,max_parallel_threads=1).run(run).result().data(0)['density_matrix']);return float(np.vdot(target,dm@target).real)


def test(name,n,top,seed):
    row=evaluate(name,n,top,seed);dyn=run(row);q=circuit_for(name,n,seed);n=q.num_qubits;weights={(a,b):k for a,b,k in row['edge_weights']};prior_key=row['risk_proxy']['r28_route'];a,al=reproduce(row,prior_key);candidate=dyn['risk_proxy'];b=qasm2.loads(candidate['compiled_qasm'],custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS);bl=candidate['layout']
    assert abs(physical_score(a,edges_for(n,top),weights)['risk_proxy']-row['risk_proxy']['r28'])<1e-8
    # Selection is by pre-declared risk proxy, no simulated output observed.
    if candidate['dynamic_r29']>=row['risk_proxy']['r28']:b,bl=a,al;selected=prior_key
    else:selected=candidate['route']
    rng=np.random.default_rng(seed+71001);v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);target=Statevector(v).evolve(q).data
    for c,layout in [(a,al),(b,bl)]:assert aligned_error(permute(target,layout),Statevector(v).evolve(c).data)<1e-7
    results={}
    for profile in ('calibrated','shifted','uniform'):
        model=NoiseModel()
        for (i,j),w in weights.items():
            value=w if profile=='calibrated' else 7-w if profile=='shifted' else 3
            for u,t in ((i,j),(j,i)):model.add_quantum_error(depolarizing_error(.0015*value,2),['cx'],[u,t])
        model.add_all_qubit_quantum_error(amplitude_damping_error(.0002),['sx','x']);model.add_all_qubit_quantum_error(depolarizing_error(.000225,1),['id'])
        results[profile]={'R28':fidelity(a,al,v,target,model),'R29':fidelity(b,bl,v,target,model)}
    return {'family':name,'wires':n,'topology':top,'seed':seed,'r28_route':prior_key,'r29_route':selected,'r28_score':physical_score(a,edges_for(n,top),weights),'r29_score':physical_score(b,edges_for(n,top),weights),'fidelity':results}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();rows=[]
    panel=[('QFT',5,'line'),('QAOA',6,'grid'),('remote_phase_mesh',6,'line'),('spin_dynamics',6,'line'),('dirty_star',6,'line'),('affine_interleaved',5,'ring'),('dense_noncommuting',5,'grid'),('random_clifford_t',6,'ring')]
    for i,(name,n,top) in enumerate(panel):
        t=time.perf_counter();r=test(name,n,top,701873+137*i);rows.append(r);a.out.write_text(json.dumps({'scope':'synthetic known and shifted edge calibration; ASAP idle ticks; exact density matrix, heldout coherent inputs','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(name,r['fidelity'],round(time.perf_counter()-t,2),flush=True)
