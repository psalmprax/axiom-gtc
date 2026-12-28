"""Matched noise replay: resource-selected (never noise-selected) routes."""
import argparse,json,time
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,qasm2,transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from axiom_gtc.rolling_pauli_frame import rolling_full_unitary_candidates
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates
from axiom_gtc.commutation_frontier import frontier_candidates
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_reconciled_noise_r26 import noise
from benchmark_full_unitary_r23 import permute

def choose(q,seed):
    n=q.num_qubits;p=primitive(q);prior=full_unitary_candidates(n,p);prior.update(rolling_full_unitary_candidates(n,p));prior.update(reconciled_full_unitary_candidates(n,p));prior={'original':{'program':p},**prior};scores={};cache={}
    def add(name,c,p):
        key=qasm2.dumps(c)
        if key not in cache:
            z=transpile(c,basis_gates=BASIS,optimization_level=3,qubits_initially_zero=False,seed_transpiler=seed)

            cache[key]=z
        z=cache[key];scores[name]=((int(z.count_ops().get('cx',0)),z.depth(),len(z.data)),z,p)
    add('external_original',q,p)
    for k,row in prior.items():
        prog=row['program'];add(k,gate_program(n,prog),prog)
        if k.startswith('reconciled_') or k=='original':
            for style in ('star_high','tree_high'):add(k+'_'+style,native_circuit(n,prog,style),prog)
    def best(mode):return min(scores,key=lambda k: scores[k][0] if mode=='cx' else (scores[k][0][1],scores[k][0][0],scores[k][0][2]))
    earlier={m:best(m) for m in ('cx','depth')}
    sources={tuple(p):'original'}
    for k in earlier.values():sources.setdefault(tuple(scores[k][2]),k)
    for prog,k in sources.items():
        for name,row in frontier_candidates(n,prog).items():
            if row['program']==prog:continue
            for style in ('star_high','tree_high'):add(k+'__'+name+'_'+style,native_circuit(n,row['program'],style),row['program'])
    return {f'r26_{m}':(earlier[m],scores[earlier[m]]) for m in earlier}|{f'r28_{m}':(best(m),scores[best(m)]) for m in earlier}

def with_idles(c):
    n=c.num_qubits;ready=[0]*n;layers={}
    for inst in c.data:
        wires=[c.find_bit(w).index for w in inst.qubits];tick=max(ready[w] for w in wires)
        layers.setdefault(tick,[]).append((inst.operation,wires))
        for w in wires:ready[w]=tick+1
    out=QuantumCircuit(n);out.global_phase=c.global_phase;idle=0
    for k in range(max(ready)):
        used=set()
        for op,wires in layers[k]:out.append(op,wires);used.update(wires)
        for w in set(range(n))-used:out.id(w);idle+=1
    return out,idle

def run(name,n,seed):
    q=family(name,n,seed);n=q.num_qubits;arms=choose(q,seed);rng=np.random.default_rng(seed);v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);target=Statevector(v).evolve(q).data
    receipts={};profiles=[]
    def io(c):
        initial=list(c.layout.initial_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
        final=list(c.layout.final_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
        assert sorted(initial)==list(range(n)) and sorted(final)==list(range(n))
        return permute(v,initial),permute(target,final)
    for label,(route,(cost,c,p)) in arms.items():
        initial,expected=io(c);a=Statevector(initial).evolve(c).data;err=abs(1-abs(np.vdot(expected,a))**2);assert err<1e-8
        _,idle=with_idles(c);receipts[label]={'route':route,'cx':cost[0],'depth':cost[1],'idle_locations':idle,'ideal_infidelity':float(err)}
    for profile,p in [('uniform',0.),('uniform',.005),('heterogeneous',.005),('uniform_idle',.005)]:
        model=noise(n,p,'uniform' if profile=='uniform_idle' else profile,seed)
        if profile=='uniform_idle':model.add_all_qubit_quantum_error(depolarizing_error(p/5,1),['id'])
        sim=AerSimulator(method='density_matrix',noise_model=model,max_parallel_threads=1);vals={};cache={}
        for label,(_,(_,c,_)) in arms.items():
            initial,expected=io(c);key=(qasm2.dumps(c),initial.tobytes(),expected.tobytes())
            if key not in cache:
                circ=with_idles(c)[0] if profile=='uniform_idle' else c
                run=QuantumCircuit(n);run.set_density_matrix(np.outer(initial,initial.conj()));run.compose(circ,inplace=True);run.save_density_matrix();dm=np.array(sim.run(run).result().data(0)['density_matrix']);f=float(np.vdot(expected,dm@expected).real)
                if p==0:assert abs(f-1)<1e-7
                cache[key]=f
            vals[label]=cache[key]
        profiles.append({'profile':profile,'p':p,'fidelity':vals})
    return {'family':name,'seed':seed,'wires':n,'arms':receipts,'profiles':profiles}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();rows=[]
    for i,(name,n) in enumerate((('QFT',6),('QAOA',6),('hardware_ansatz',6),('Grover',4),('spin_dynamics',6),('dense_noncommuting',6),('random_clifford_t',6))):
        t=time.perf_counter();r=run(name,n,20271113+137*i);rows.append(r);a.out.write_text(json.dumps({'scope':'modeled gate-local and unit-tick idle noise, arbitrary coherent input; no hardware calibration','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(name,r['profiles'][-1],round(time.perf_counter()-t,2),flush=True)
