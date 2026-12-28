"""Matched fixed-input topology routing, free logical output permutation.
External Qiskit SABRE routes (three seeds) vs R28 and topology-native R29.
Every admitted circuit is independently verified on zero and arbitrary inputs.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import qiskit
from qiskit import QuantumCircuit,qasm2,transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from axiom_gtc.full_unitary_r28 import full_unitary_r28_candidates
from axiom_gtc.topological_affine import topological_candidates,Coupling
from axiom_gtc.modular_phase_geometry import modular_phase_candidates
from axiom_gtc.commutation_frontier import frontier_candidates
from benchmark_affine_frontier_r28 import custom
from benchmark_joint_observable_r22 import primitive,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_full_unitary_r23 import aligned_error,permute

def edges_for(n,top):
    edges=[(i,i+1) for i in range(n-1)]
    if top=='ring':edges.append((0,n-1))
    elif top=='grid':
        width=3 if n%3==0 else 4 if n%4==0 else 2
        edges=[(i,i+1) for i in range(n-1) if i%width!=width-1]+[(i,i+width) for i in range(n-width)]
    return edges

def physical_score(q,edges,weights):
    cx=[];n=q.num_qubits
    for inst in q.data:
        if inst.operation.name=='cx':
            c,t=[q.find_bit(v).index for v in inst.qubits];k=tuple(sorted((c,t)));assert k in weights;cx.append(k)
    used=[0]*n
    for inst in q.data:
        for v in inst.qubits:used[q.find_bit(v).index]+=1
    depth=q.depth();idle=n*depth-sum(used)
    return {'cx':len(cx),'depth':depth,'gates':len(q.data),'weighted_cx':sum(weights[k] for k in cx),'idle_ticks':idle,'risk_proxy':sum(weights[k] for k in cx)+.15*idle}

def circuit_for(name,n,seed):
    if name=='remote_phase_mesh':
        q=QuantumCircuit(n);r=random.Random(seed)
        for _ in range(3):
            for i in range(n//2):
                j=n-1-i;q.cx(i,j);q.rz(r.uniform(-1,1),j);q.cx(i,j)
            q.h(0)
        return q
    return custom(name,n,seed)

def evaluate(name,n,top,seed):
    q=circuit_for(name,n,seed);n=q.num_qubits;p=primitive(q);edges=edges_for(n,top);coupling=CouplingMap([list(e) for a,b in edges for e in ((a,b),(b,a))]);rng=random.Random(seed+1);weights={tuple(sorted(e)):rng.randrange(1,7) for e in edges};graph=Coupling(n,edges,weights)
    rng=np.random.default_rng(seed);v=np.zeros(1<<n,complex);v[0]=1;inputs=[v]
    for _ in range(2):
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);inputs.append(v)
    refs=[Statevector(a).evolve(q).data for a in inputs]
    cache={};ext={};prior={};new={};refused=[];compiled={};sources={}
    def assess(key,c,ret,route_seed,route_native=False):
        identity=(qasm2.dumps(c),route_seed,route_native)
        if identity not in cache:
            t=time.perf_counter();z=transpile(c,basis_gates=BASIS,coupling_map=coupling,initial_layout=list(range(n)),layout_method='trivial',routing_method='none' if route_native else 'sabre',optimization_level=3,qubits_initially_zero=False,seed_transpiler=route_seed)
            initial=list(z.layout.initial_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));final=list(z.layout.final_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));assert sorted(initial)==sorted(final)==list(range(n));assert initial==list(range(n))
            error=max(aligned_error(permute(b,final),Statevector(permute(a,initial)).evolve(z).data) for a,b in zip(inputs,refs))
            if error>1e-7:cache[identity]={'refused':float(error)}
            else:cache[identity]={**physical_score(z,edges,weights),'max_error':float(error),'checks':len(inputs),'seconds':time.perf_counter()-t,'final_layout':final}
            compiled[identity]=z
        r=cache[identity]
        if 'refused' in r:refused.append({'route':key,'error':r['refused']});return
        ret[key]=r
    # Multiple fixed external routing seeds; identical coupling and input mapping.
    for rs in (seed,seed+1,seed+2):
        assess('external_original_'+str(rs),q,ext,rs)
        for style in ('star_high','tree_high'):assess('external_'+style+'_'+str(rs),native_circuit(n,p,style),ext,rs)
    routes=full_unitary_r28_candidates(n,p,include_geometry=False,exact_cap=0)
    for k,row in routes.items():
        prog=row['program'];sources[k]=prog
        # Repeated native spellings for incumbent candidate, same routing seed.
        for style in ('star_high','tree_high'):assess(k+'__'+style,native_circuit(n,prog,style),prior,seed)
    # Include external incumbent as fallback for all objectives.
    def rank(m,r):return (r[m],r['depth'],r['cx'],r['gates'])
    bestsrc={'original':p};first_prior=dict(prior)
    for m in ('cx','depth','risk_proxy'):
        k=min(first_prior,key=lambda k:rank(m,first_prior[k]));src=k.rsplit('__',1)[0];bestsrc[src]=sources[src]
        # Repeat best incumbent with additional external seeds.
        for rs in (seed+1,seed+2):assess(k+'_'+str(rs),native_circuit(n,sources[src],k.rsplit('__',1)[-1]),prior,rs)
    unique=set()
    for k,prog in bestsrc.items():
        if prog in unique:continue
        unique.add(prog)
        versions={'direct':prog};
        for mk,mv in modular_phase_candidates(n,prog).items():
            if mv['program']!=prog:versions[mk]=mv['program']
        # Use a fixed pair of R28 exact commutation orders for native topology search.
        for label,row in frontier_candidates(n,prog,exact_cap=0).items():
            if label in ('cluster_affine_depth','mono_first_affine_cx') and row['program']!=prog:versions[label]=row['program']
        for vlabel,v in versions.items():
            for route,info in topological_candidates(n,v,edges,weights=weights,exact_cap=0).items():
                graph.check(info['program']);c=native_circuit(n,info['program'],'star_high');assess(k+'__'+vlabel+'__'+route,c,new,seed,True)
    result={'family':name,'wires':n,'topology':top,'seed':seed,'edge_weights':[[a,b,weights[a,b]] for a,b in sorted(weights)],'external':ext,'r28_routes':prior,'r29_routes':new,'refused':refused}
    incumbent={**ext,**prior}
    for m in ('cx','depth','risk_proxy'):
        e=min(ext,key=lambda k:rank(m,ext[k]));r=min(incumbent,key=lambda k:rank(m,incumbent[k]));joined={**incumbent,**new};b=min(joined,key=lambda k:rank(m,joined[k]));result[m]={'external':ext[e][m],'external_route':e,'r28':incumbent[r][m],'r28_route':r,'r29':joined[b][m],'r29_route':b}
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int,default=99);a=ap.parse_args();rows=[]
    panel=[('QFT',6,'line',20262239),('QAOA',6,'line',20262240),('remote_phase_mesh',8,'line',183701),('parity_lattice',8,'line',183838),('dirty_star',8,'line',183975),('random_clifford_t',7,'ring',184112),('QAOA',8,'grid',184249),('spin_dynamics',8,'line',184386),('dense_noncommuting',8,'grid',184523),('mixed_radix_arithmetic',9,'grid',184660),('affine_interleaved',8,'ring',184797),('phase_cube',5,'line',184934)]
    for i,(name,n,top,seed) in enumerate(panel):
        if i<a.start or i>=a.start+a.limit:continue
        t=time.perf_counter();r=evaluate(name,n,top,seed);rows.append(r);a.out.write_text(json.dumps({'qiskit':qiskit.__version__,'panel':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,name,top,r['cx'],r['depth'],r['risk_proxy'],round(time.perf_counter()-t,2),flush=True)
