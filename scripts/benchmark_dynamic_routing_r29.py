"""Dynamic permutation/dirty-wire beam versus frozen topology comparison."""
import argparse,json,time
from pathlib import Path
import numpy as np
from qiskit import qasm2,transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from axiom_gtc.dynamic_topology_routing import dynamic_routing_candidates
from axiom_gtc.full_unitary_r28 import full_unitary_r28_candidates
from axiom_gtc.modular_phase_geometry import modular_phase_candidates
from benchmark_topological_r29 import circuit_for,edges_for,physical_score
from benchmark_joint_observable_r22 import primitive,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_full_unitary_r23 import aligned_error,permute

def run(row):
    n=row['wires'];seed=row['seed'];q=circuit_for(row['family'],n,seed);n=q.num_qubits;p=primitive(q);edges=edges_for(n,row['topology']);weights={(a,b):k for a,b,k in row['edge_weights']};coupling=CouplingMap([list(e) for a,b in edges for e in ((a,b),(b,a))]);prior=full_unitary_r28_candidates(n,p,include_geometry=False,exact_cap=0)
    sources={'original':p};
    for m in ('cx','depth','risk_proxy'):
        k=row[m]['r28_route']
        if k.startswith('external_'):continue
        base=k.rsplit('__',1)[0]
        if base in prior:sources[base]=prior[base]['program']
    rng=np.random.default_rng(seed);v=np.zeros(1<<n,complex);v[0]=1;inputs=[v]
    for _ in range(2):
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);inputs.append(v)
    refs=[Statevector(a).evolve(q).data for a in inputs];routes={};compiled={};refused=[];seen=set()
    for name,prog in sources.items():
        if prog in seen:continue
        seen.add(prog);start=time.perf_counter();candidates=dynamic_routing_candidates(n,prog,edges,weights=weights,beam_width=8);secs=time.perf_counter()-start
        for k,r in candidates.items():
            c=native_circuit(n,r['program'],'star_high');z=transpile(c,basis_gates=BASIS,coupling_map=coupling,initial_layout=list(range(n)),layout_method='trivial',routing_method='none',optimization_level=3,qubits_initially_zero=False,seed_transpiler=seed)
            initial=list(z.layout.initial_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));final=list(z.layout.final_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));assert initial==list(range(n));final=[final[r['final_layout'][i]] for i in range(n)];assert sorted(final)==list(range(n))
            err=max(aligned_error(permute(b,final),Statevector(a).evolve(z).data) for a,b in zip(inputs,refs));key=name+'__'+k
            if err>1e-7:refused.append({'route':key,'error':float(err)});continue
            routes[key]={**physical_score(z,edges,weights),'max_error':float(err),'checks':len(inputs),'seconds':secs,'expanded':r['expanded'],'final_layout':final};compiled[key]=qasm2.dumps(z)
    result={'family':row['family'],'wires':n,'topology':row['topology'],'seed':seed,'routes':routes,'refused':refused}
    for m in ('cx','depth','risk_proxy'):
        best=min(routes,key=lambda k:(routes[k][m],routes[k]['cx'],routes[k]['depth']));d=routes[best][m];result[m]={'r28':row[m]['r28'],'fixed_r29':row[m]['r29'],'dynamic_r29':d,'combined':min(row[m]['r29'],d),'route':best,'compiled_qasm':compiled[best],'layout':routes[best]['final_layout']}
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int,default=99);a=ap.parse_args();rows=[]
    for i,r in enumerate(json.loads(a.input.read_text())['panel']):
        if i<a.start or i>=a.start+a.limit:continue
        t=time.perf_counter();v=run(r);rows.append(v);a.out.write_text(json.dumps({'panel':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,v['family'],{m:{k:x for k,x in v[m].items() if k not in ('compiled_qasm','layout')} for m in ('cx','depth','risk_proxy')},round(time.perf_counter()-t,2),flush=True)
