"""Stronger wide comparator: actual old R26 bounded windows, and independent
Qiskit Clifford synthesis alternatives (full, greedy, layers)."""
import argparse,json,time
from pathlib import Path
import qiskit,random
from qiskit import QuantumCircuit,transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Clifford
from qiskit.synthesis import synth_clifford_full,synth_clifford_greedy,synth_clifford_layers
from benchmark_wide_affine_r28 import external,score
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates
from axiom_gtc.commutation_frontier import frontier_candidates
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from axiom_gtc.rolling_pauli_frame import rolling_full_unitary_candidates
from axiom_gtc.pauli_subspace_compiler import diagonal_walk
from axiom_gtc.continuous_heisenberg import PhaseAngle as A

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    def save(row):rows.append(row);a.out.write_text(json.dumps({'qiskit':qiskit.__version__,'rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(row,flush=True)
    for n in (64,128):
        for flip in (False,True):
            c=gate_program(n,tuple(('CX',i,0) if flip else ('CX',0,i) for i in range(1,n)));target=Clifford(c);out={'original':score(external(c,71))}
            for k,fn in [('full',synth_clifford_full),('greedy',synth_clifford_greedy),('layers',synth_clifford_layers)]:
                b=external(fn(target),71);assert Clifford(b)==target;out[k]=score(b)
            save({'family':'dirty_fanin' if flip else 'dirty_fanout','wires':n,'controls':out})
    for n in (64,128):
        p=tuple(('R',0,m<<(3*j),A.pi(1 if (m+j)%2 else -1,8)) for j in range(n//3) for m in range(1,8));b=diagonal_walk(p)
        save({'family':'disconnected_phase_cube','wires':n,'old_R23_diagonal_walk':score(external(native_circuit(n,b,'star_high'),71))})
    n=64;q=family('spin_dynamics',n,128173);prim=primitive(q);out={};t=time.perf_counter()
    routes=full_unitary_candidates(n,prim,windows=(8,16,32));routes.update(rolling_full_unitary_candidates(n,prim,windows=(8,16,32)));routes.update(reconciled_full_unitary_candidates(n,prim,windows=(8,16,32)))
    circuits={}
    for name,row in routes.items():
        for style in ('star_high','tree_high'):
            k=name+'_'+style;b=transpile(native_circuit(n,row['program'],style),basis_gates=BASIS,optimization_level=3,qubits_initially_zero=False,seed_transpiler=71);out[k]=score(b);circuits[k]=b
    def permutation(order):
        qc=QuantumCircuit(n);at=list(range(n))
        for i,dest in enumerate(order):
            pos=at.index(i)
            if pos!=dest:qc.swap(pos,dest);at[pos],at[dest]=at[dest],at[pos]
        return qc
    best={}
    for m in ('cx','depth'):
        k=min(out,key=lambda k:out[k][m]);b=circuits[k]
        initial=list(b.layout.initial_index_layout(filter_ancillas=True)) if b.layout is not None else list(range(n));final=list(b.layout.final_index_layout(filter_ancillas=True)) if b.layout is not None else list(range(n));assert sorted(initial)==sorted(final)==list(range(n))
        c=permutation(initial);c.compose(b,inplace=True);c.compose(permutation(final).inverse(),inplace=True)
        prep=QuantumCircuit(n);rr=random.Random(71)
        for j in range(n):prep.ry(rr.uniform(-1,1),j);prep.rz(rr.uniform(-1,1),j)
        echo=prep.copy();echo.compose(q,inplace=True);echo.compose(c.inverse(),inplace=True);echo.compose(prep.inverse(),inplace=True);echo.save_amplitudes([0]);sim=AerSimulator(method='matrix_product_state',matrix_product_state_truncation_threshold=1e-15,max_parallel_threads=1);amp=complex(sim.run(echo).result().data(0)['amplitudes'][0]);assert abs(1-abs(amp)**2)<1e-7
        best[m]={'route':k,**out[k],'mps_echo':abs(amp)**2}
    # Apply R28 to both measured best incumbent routes as well as original.
    candidates={};qc_routes={}
    for key,prog in [('original',prim)]+[(r['route'],routes[r['route'].rsplit('_',2)[0]]['program']) for r in best.values()]:
        for name,row in frontier_candidates(n,prog).items():
            k=key+'__'+name;b=transpile(native_circuit(n,row['program'],'star_high'),basis_gates=BASIS,optimization_level=3,qubits_initially_zero=False,seed_transpiler=71);candidates[k]=score(b);qc_routes[k]=b
    selected={}
    for m in ('cx','depth'):
        k=min(candidates,key=lambda k:(candidates[k][m],candidates[k]['depth' if m=='cx' else 'cx']));b=qc_routes[k]
        initial=list(b.layout.initial_index_layout(filter_ancillas=True)) if b.layout is not None else list(range(n));final=list(b.layout.final_index_layout(filter_ancillas=True)) if b.layout is not None else list(range(n));assert sorted(initial)==sorted(final)==list(range(n))
        c=permutation(initial);c.compose(b,inplace=True);c.compose(permutation(final).inverse(),inplace=True)
        checks=[]
        for seed in (71,83):
            prep=QuantumCircuit(n);rr=random.Random(seed)
            for j in range(n):prep.ry(rr.uniform(-1,1),j);prep.rz(rr.uniform(-1,1),j)
            echo=prep.copy();echo.compose(q,inplace=True);echo.compose(c.inverse(),inplace=True);echo.compose(prep.inverse(),inplace=True);echo.save_amplitudes([0]);sim=AerSimulator(method='matrix_product_state',matrix_product_state_truncation_threshold=1e-15,max_parallel_threads=1);amp=complex(sim.run(echo).result().data(0)['amplitudes'][0]);assert abs(1-abs(amp)**2)<1e-7;checks.append(abs(amp)**2)
        selected[m]={'route':k,**candidates[k],'mps_echo':checks,'incumbent_retained':candidates[k][m]>best[m][m]}
    save({'family':'spin_dynamics','wires':64,'r26_bounded_routes':out,'best':best,'r28_routes':candidates,'r28_selected':selected,'seconds':time.perf_counter()-t})
