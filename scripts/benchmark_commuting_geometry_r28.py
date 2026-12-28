"""Additional preregistered multi-axis geometry routes over the R28 panel."""
import argparse,gzip,json,time
from pathlib import Path
from functools import partial
import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Statevector
from axiom_gtc.commuting_geometry import commuting_geometry_candidates
from benchmark_affine_frontier_r28 import custom,selected_rows,native_for
from benchmark_joint_observable_r22 import primitive
from benchmark_reconciled_full_r26 import native_circuit,metrics
from benchmark_full_unitary_r23 import aligned_error
ROOT=Path(__file__).resolve().parents[1]

def run(row,fresh):
    n=row['wires'];q=custom(row['family'],n,row['seed'])
    n=q.num_qubits
    import benchmark_joint_observable_r22 as br
    old=br.transpile
    if fresh:br.transpile=partial(old,qubits_initially_zero=False)
    try:prim=primitive(q)
    finally:br.transpile=old
    # Fixed independent seeds; same source for all new routes.
    rng=np.random.default_rng(row['seed']);zero=np.zeros(1<<n,complex);zero[0]=1;ins=[zero]
    for _ in range(2 if fresh else 1):
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);ins.append(v)
    refs=[Statevector(a).evolve(q).data for a in ins];cache={};new={};refused={}
    # Broad geometry is expensive; retain bounded 24/64 windows for dense cases.
    windows=(24,64,0) if len(prim)<=192 else (24,64)
    start=time.perf_counter();routes=commuting_geometry_candidates(n,prim,windows=windows);synth=time.perf_counter()-start
    for k,r in routes.items():
        if r['program']==prim:continue
        for style in ('star_high','tree_high'):
            c=native_circuit(n,r['program'],style);key=qasm2.dumps(c)
            if key not in cache:
                try:cache[key]=metrics(c,refs,ins,row['seed'],fresh)
                except AssertionError as e:
                    raw=max(aligned_error(b,Statevector(a).evolve(c).data) for a,b in zip(ins,refs))
                    if raw>=1e-7:raise ArithmeticError('raw geometry failed independent replay') from e
                    cache[key]={'refused':'external transpilation exceeded 1e-7 replay tolerance','raw_error':raw,'external_error':str(e)}
            if 'refused' in cache[key]:refused[k+'_'+style]=cache[key];continue
            new[k+'_'+style]={**cache[key],'synthesis_seconds':synth,'windows':len(r['windows']),'largest_group':max((w['largest_group'] for w in r['windows']),default=0),'phase_certificates':sum(w['phase_certificates'] for w in r['windows'])}
    result={'family':row['family'],'wires':n,'seed':row['seed'],'new_routes':new,'refused_routes':refused}
    for m in ('cx','depth'):
        best=min(new,key=lambda k:new[k][m]) if new else None;val=new[best][m] if best else None
        result[m]={'r28_frontier':row[m]['r28'],'geometry_best':val,'geometry_route':best,'combined':min(row[m]['r28'],val) if val is not None else row[m]['r28']}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();data=json.loads(a.input.read_text());rows=[]
    for r in data['rows']:
        if 'cx' not in r:continue
        t=time.perf_counter();x=run(r,data['panel']!='frozen');rows.append(x);a.out.write_text(json.dumps({'panel':data['panel'],'rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(x['family'],x['cx'],x['depth'],round(time.perf_counter()-t,2),flush=True)
