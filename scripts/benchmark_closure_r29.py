"""Frozen R28 all-to-all comparison: repeated exact Clifford phase closure
and modular symplectic optimizations, including actual selected R28 routes.
"""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Statevector
from axiom_gtc.clifford_phase_closure import closure_candidates
from axiom_gtc.modular_phase_geometry import modular_phase_candidates,_split
from axiom_gtc.modular_symplectic import modular_symplectic_candidates
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.commutation_frontier import frontier_candidates
from axiom_gtc.affine_phase_network import affine_phase_candidates
from axiom_gtc.parallel_affine_stars import parallel_stars
from axiom_gtc.commuting_geometry import commuting_geometry_candidates
from benchmark_affine_frontier_r28 import custom,selected_rows
from benchmark_joint_observable_r22 import primitive
from benchmark_reconciled_full_r26 import native_circuit,metrics
from benchmark_full_unitary_r23 import aligned_error
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'benchmarks/affine_frontier_r28'
def load(name):return json.load(gzip.open(D/(name+'.json.gz'),'rt'))

def reconstruct(n,p,name):
    if name.startswith('geometry_'):
        route=name
        for style in ('star_high','tree_high'):
            if route.endswith('_'+style):route=route[:-len(style)-1]
        width=int(route.split('_')[1]);return commuting_geometry_candidates(n,p,windows=(width,))[route]['program']
    if '__' not in name:return p if name=='original' else selected_rows(n,p,[name])[name]
    source,route=name.split('__',1);base=p if source=='original' else selected_rows(n,p,[source])[source]
    for style in ('star_high','tree_high'):
        if route.endswith('_'+style):route=route[:-len(style)-1]
    if route=='parallel_original':return parallel_stars(n,base)['program']
    if route in ('affine_cx','affine_depth'):return affine_phase_candidates(n,base,exact_cap=12000)[route]['program']
    return frontier_candidates(n,base)[route]['program']

def run(row,g,fresh):
    from functools import partial
    import benchmark_joint_observable_r22 as br
    n=row['wires'];q=custom(row['family'],n,row['seed']);n=q.num_qubits;old=br.transpile
    if fresh:br.transpile=partial(old,qubits_initially_zero=False)
    try:p=primitive(q)
    finally:br.transpile=old
    rng=np.random.default_rng(row['seed']);v=np.zeros(1<<n,complex);v[0]=1;inputs=[v]
    for _ in range(2 if fresh else 1):
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);inputs.append(v)
    refs=[Statevector(a).evolve(q).data for a in inputs]
    sources={'original':p};
    for m in ('cx','depth'):
        name=g[m]['geometry_route'] if g[m]['combined']<row[m]['r28'] else row[m]['r28_route']
        sources[name]=reconstruct(n,p,name)
    receipts={};refused=[];cache={};seen=set()
    for name,prog in sources.items():
        if prog in seen:continue
        seen.add(prog);start=time.perf_counter();routes=closure_candidates(n,prog,windows=(16,64,0) if len(prog)<300 else (16,64))
        has_dyadic=any(_split(r[3] if isinstance(r[3],A) else A.radians(r[3]))[0] for r in prog if r[0]=='R')
        if has_dyadic:
            routes.update(modular_phase_candidates(n,prog,move_cap=20000))
            # Run transported geometry only on the primitive source, bounded.
            if name=='original':routes.update(modular_symplectic_candidates(n,prog,windows=(24,64,0) if len(prog)<200 else (24,64)))
        seconds=time.perf_counter()-start
        for k,r in routes.items():
            if r['program']==prog:continue
            for style in ('star_high','tree_high'):
                c=native_circuit(n,r['program'],style);key=qasm2.dumps(c)
                if key not in cache:
                    try:cache[key]=metrics(c,refs,inputs,row['seed'],fresh)
                    except AssertionError as e:
                        err=max(aligned_error(b,Statevector(a).evolve(c).data) for a,b in zip(inputs,refs))
                        if err>1e-7:raise ArithmeticError('raw R29 circuit incorrect') from e
                        cache[key]={'refused':str(e),'raw_error':err}
                route=name+'__'+k+'_'+style
                if 'refused' in cache[key]:refused.append({'route':route,**cache[key]});continue
                receipts[route]={**cache[key],'synthesis_seconds':seconds,'certificates':len(r.get('receipts',r.get('records',r.get('modular_receipts',()))))}
    result={'family':row['family'],'wires':n,'seed':row['seed'],'new_routes':receipts,'refused':refused}
    for m in ('cx','depth'):
        chosen=min(receipts,key=lambda k:receipts[k][m]) if receipts else None;metric=receipts[chosen][m] if chosen else None
        result[m]={'r28':g[m]['combined'],'r29_new':metric,'r29':min(g[m]['combined'],metric) if metric is not None else g[m]['combined'],'external':row[m]['external'],'r29_route':chosen}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--panel',choices=('frozen','r26fresh','fresh'),required=True);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[];data=[r for r in load(a.panel)['rows'] if 'cx' in r];geometry=load('geometry-'+a.panel)['rows'];assert len(data)==len(geometry)
    for r,g in zip(data,geometry):
        t=time.perf_counter();x=run(r,g,a.panel!='frozen');rows.append(x);a.out.write_text(json.dumps({'panel':a.panel,'rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(r['family'],x['cx'],x['depth'],len(x['refused']),round(time.perf_counter()-t,2),flush=True)
