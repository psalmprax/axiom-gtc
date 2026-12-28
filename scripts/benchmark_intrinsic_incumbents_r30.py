"""Actual algorithm-family replay from R29's unchanged full-unitary panels.
R30 only adds certified proposals; previously validated R29 metrics retained.
"""
import argparse,gzip,json,time
from pathlib import Path
from functools import partial
import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Statevector
from axiom_gtc.modular_phase_geometry import modular_phase_candidates
from axiom_gtc.modular_symplectic import modular_symplectic_candidates
from axiom_gtc.clifford_phase_closure import closure_candidates
from axiom_gtc.intrinsic_symplectic_r30 import intrinsic_affine_candidates,intrinsic_symplectic_candidates
from benchmark_closure_r29 import reconstruct
from benchmark_affine_frontier_r28 import custom
from benchmark_joint_observable_r22 import primitive
from benchmark_reconciled_full_r26 import native_circuit,metrics
from benchmark_full_unitary_r23 import aligned_error
ROOT=Path(__file__).resolve().parents[1]
def load(path):return json.load(gzip.open(ROOT/'benchmarks'/path,'rt'))

def r29_source(n,p,name):
    src,route=name.rsplit('__',1);base=p if src=='original' else reconstruct(n,p,src)
    for style in ('star_high','tree_high'):
        if route.endswith('_'+style):route=route[:-len(style)-1]
    if route.startswith('closure_'):
        w=int(route.split('_')[1]);return closure_candidates(n,base,windows=(w,))[route]['program']
    if route.startswith('modular_geometry_'):
        w=int(route.split('_')[2]);return modular_symplectic_candidates(n,base,windows=(w,))[route]['program']
    if route.startswith('modular_'):return modular_phase_candidates(n,base,move_cap=20000)[route]['program']
    raise ValueError(route)

def run(row,g,old,fresh):
    n=row['wires'];q=custom(row['family'],n,row['seed']);n=q.num_qubits
    import benchmark_joint_observable_r22 as br
    prev=br.transpile
    if fresh:br.transpile=partial(prev,qubits_initially_zero=False)
    try:p=primitive(q)
    finally:br.transpile=prev
    rng=np.random.default_rng(row['seed']);v=np.zeros(1<<n,complex);v[0]=1;inputs=[v]
    for _ in range(2 if fresh else 1):v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);inputs.append(v)
    refs=[Statevector(a).evolve(q).data for a in inputs];sources={'original':p}
    for m in ('cx','depth'):
        if old[m]['r29']<g[m]['combined']:
            name=old[m]['r29_route'];sources[name]=r29_source(n,p,name)
        else:
            name=g[m]['geometry_route'] if g[m]['combined']<row[m]['r28'] else row[m]['r28_route'];sources[name]=reconstruct(n,p,name)
    cache={};new={};seen=set();refused=[]
    for name,prog in sources.items():
        if prog in seen:continue
        seen.add(prog);t=time.perf_counter();routes=intrinsic_affine_candidates(n,prog,state_cap=1<<18)
        if name=='original':routes.update(intrinsic_symplectic_candidates(n,prog,windows=(64,0) if len(prog)<200 else (64,),state_cap=1<<18))
        sec=time.perf_counter()-t
        for k,r in routes.items():
            if r['program']==prog or not r['certificates']:continue
            for style in ('star_high','tree_high'):
                c=native_circuit(n,r['program'],style);key=qasm2.dumps(c)
                if key not in cache:
                    try:cache[key]=metrics(c,refs,inputs,row['seed'],fresh)
                    except AssertionError as e:
                        err=max(aligned_error(b,Statevector(a).evolve(c).data) for a,b in zip(inputs,refs))
                        if err>1e-7:raise ArithmeticError('raw intrinsic candidate incorrect') from e
                        cache[key]={'refused':str(e),'raw_error':err}
                label=name+'__'+k+'_'+style
                if 'refused' in cache[key]:refused.append({'route':label,**cache[key]});continue
                new[label]={**cache[key],'synthesis_seconds':sec,'certificates':len(r['certificates'])}
    result={'family':row['family'],'wires':n,'seed':row['seed'],'new_routes':new,'refused':refused}
    for m in ('cx','depth'):
        k=min(new,key=lambda k:new[k][m]) if new else None;v=new[k][m] if k else None;result[m]={'R29':old[m]['r29'],'R30':min(old[m]['r29'],v) if v is not None else old[m]['r29'],'external':old[m]['external'],'route':k}
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();rows=[]
    for panel in ('frozen','r26fresh','fresh'):
        base=[r for r in load(f'affine_frontier_r28/{panel}.json.gz')['rows'] if 'cx' in r];geometry=load(f'affine_frontier_r28/geometry-{panel}.json.gz')['rows'];previous=load(f'topological_modular_r29/closure-{panel}.json.gz')['rows'];assert len(base)==len(geometry)==len(previous)
        for r,g,o in zip(base,geometry,previous):
            if r['family'] not in ('random_clifford_t','Grover','coherent_repetition','mixed_radix_arithmetic','phase_cube'):continue
            t=time.perf_counter();v=run(r,g,o,panel!='frozen');v['panel']=panel;rows.append(v);a.out.write_text(json.dumps({'scope':'prior ordinary algorithm families, exact output replay','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(panel,r['family'],v['cx'],v['depth'],len(v['refused']),round(time.perf_counter()-t,2),flush=True)
