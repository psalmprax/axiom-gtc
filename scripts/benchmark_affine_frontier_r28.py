"""Frozen R26 comparison, plus new holdout. Exact projective certificates and
independent Qiskit state evolution. No clean-ancilla assumptions in new panel.
"""
import argparse,gzip,json,random,time
from pathlib import Path
from functools import partial
import numpy as np
import qiskit
from qiskit import QuantumCircuit,qasm2,transpile
from qiskit.quantum_info import Statevector,Operator
from axiom_gtc.affine_phase_network import affine_phase_candidates
from axiom_gtc.commutation_frontier import frontier_candidates
from axiom_gtc.parallel_affine_stars import parallel_stars
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from axiom_gtc.rolling_pauli_frame import rolling_full_unitary_candidates
from axiom_gtc.native_pauli_emission import recover_controlled_phases,native_pauli_rows
from axiom_gtc.continuous_heisenberg import PhaseAngle
from benchmark_reconciled_full_r26 import native_circuit,metrics
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
ROOT=Path(__file__).resolve().parents[1]

def selected_rows(n,prim,names):
    out={};r26=full=rolling=None
    for name in set(names):
        if name.startswith('phase_recovered_') or name.startswith('native_control_'):
            out[name]=prim;continue
        base=name
        for suffix in ('_star_high','_star_low','_tree_high'):
            if base.endswith(suffix):base=base[:-len(suffix)];break
        if base.startswith('reconciled_'):
            width=int(base.split('_')[1]);r26=reconciled_full_unitary_candidates(n,prim,windows=(width,))
            out[name]=r26[base]['program']
        elif base.startswith('rolling_full_'):
            width=int(base.split('_')[2]);rolling=rolling_full_unitary_candidates(n,prim,windows=(width,))
            out[name]=rolling[base]['program']
        elif base=='native_compaction' or base.startswith('window_'):
            width=8 if base=='native_compaction' else int(base.split('_')[1]);full=full_unitary_candidates(n,prim,windows=(width,))
            out[name]=full[base]['program']
        else:raise ValueError(name)
    return out

def native_for(n,p,name):
    for suffix in ('star_high','star_low','tree_high'):
        if name.endswith(suffix):return native_circuit(n,p,suffix)
    return gate_program(n,p)

def custom(name,n,seed):
    r=random.Random(seed);q=QuantumCircuit(n)
    if name=='dirty_star':
        for i in range(1,n):q.cx(0,i)
        q.rz(.173,0)
        for i in range(1,n):q.cx(i,0)
    elif name=='phase_cube':
        for k in range(1,1<<min(n,5)):
            bits=[i for i in range(n) if k>>i&1]
            for i in bits[:-1]:q.cx(i,bits[-1])
            q.rz(r.choice([-1,1])*np.pi/8,bits[-1])
            for i in reversed(bits[:-1]):q.cx(i,bits[-1])
        for i in range(n-1):q.cx(i,i+1)
    elif name=='affine_interleaved':
        for _ in range(5*n):
            i,j=r.sample(range(n),2);q.cx(i,j);q.rz(r.choice([-1,1])*np.pi/4,j)
            if r.random()<.25:q.x(i)
            if r.random()<.2:q.h(r.randrange(n))
    elif name=='parity_lattice':
        for shift in range(3):
            for k in range(n):
                b=[k,(k+1)%n,(k+3)%n];q.cx(b[0],b[2]);q.cx(b[1],b[2]);q.rz(.13*(k+1),b[2]);q.cx(b[1],b[2]);q.cx(b[0],b[2]);
            q.h(shift%n)
    else:return family(name,n,seed)
    return q

def evaluate(row,prior=None,*,fresh=False):
    q=custom(row['family'],row['input_wires'],row['seed']);n=q.num_qubits
    if n>14:return {'family':row['family'],'wires':n,'scope':'wide separately'}
    import benchmark_joint_observable_r22 as br
    old=br.transpile
    if fresh:br.transpile=partial(old,qubits_initially_zero=False)
    try:prim=primitive(q)
    finally:br.transpile=old
    rng=np.random.default_rng(row['seed']);zero=np.zeros(1<<n,complex);zero[0]=1
    ins=[zero];v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);ins.append(v)
    if fresh:
        v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);ins.append(v)
    refs=[Statevector(a).evolve(q).data for a in ins];cache={};receipts={};r26={};new={};external={}
    def assess(name,c,ret,**extra):
        key=qasm2.dumps(c)
        if key not in cache:cache[key]=metrics(c,refs,ins,row['seed'],fresh)
        ret[name]={**cache[key],**extra}
    assess('original',q,external);assess('primitive',gate_program(n,prim),external)
    for style in ('star_high','star_low','tree_high'):assess('native_'+style,native_circuit(n,prim,style),external)
    # Fresh panels recompute R26 portfolio. Frozen panels use previously selected
    # R26 routes, with exact metrics repeated in the same process.
    if prior:
        names=[prior[m]['candidate'] for m in ('cx','depth')];sources=selected_rows(n,prim,names)
    else:
        allp=full_unitary_candidates(n,prim);allp.update(rolling_full_unitary_candidates(n,prim));allp.update(reconciled_full_unitary_candidates(n,prim))
        rows_by_name={}
        for name,val in allp.items():
            p=val['program'];assess(name,gate_program(n,p),r26);rows_by_name[name]=p
            if name.startswith('reconciled_'):
                for style in ('star_high','star_low','tree_high'):
                    k=name+'_'+style;assess(k,native_circuit(n,p,style),r26);rows_by_name[k]=p
        sources={min(r26,key=lambda k:(r26[k][m],r26[k]['gates'])):None for m in ('cx','depth')}
        sources={k:rows_by_name[k] for k in sources}
        # R26 also admits original exact native spelling when phase recovery is available.
        if recover_controlled_phases(prim)[1]:
            for style in ('star_high','star_low','tree_high'):
                k='phase_recovered_'+style;assess(k,native_circuit(n,prim,style),r26);sources[k]=prim
    for name,p in sources.items():assess(name,native_for(n,p,name),r26)
    distinct={};
    for name,p in {'original':prim,**sources}.items():distinct.setdefault(tuple(p),name)
    for p,name in distinct.items():
        start=time.perf_counter();routes=frontier_candidates(n,p)
        routes.update({k:{'program':r['program'],'affine_blocks':r['blocks']} for k,r in affine_phase_candidates(n,p,exact_cap=12_000).items()})
        routes['parallel_original']=parallel_stars(n,p)
        synthesis=time.perf_counter()-start
        for k,r in routes.items():
            if r['program']==p:continue
            info={'synthesis_seconds':synthesis,'inversions':r.get('order',{}).get('commuting_inversions',0),'star_blocks':len(r.get('star_blocks',r.get('blocks',()) if k=='parallel_original' else ())), 'affine_blocks':len(r.get('affine_blocks',()))}
            # Native gate recovery and standard emitter are both admitted; selection is measured, not proxy only.
            for style in ('star_high','tree_high'):
                assess(name+'__'+k+'_'+style,native_circuit(n,r['program'],style),new,**info)
    # Independent ZX optimizer is meaningful on admitted exact Clifford+T subclass.
    if fresh and row['family']=='random_clifford_t':
        import pyzx
        z=pyzx.Circuit.from_qasm(qasm2.dumps(q));g=z.to_graph();pyzx.simplify.full_reduce(g);z2=pyzx.extract_circuit(g).to_basic_gates()
        try:assess('pyzx',qasm2.loads(z2.to_qasm()),external)
        except (ValueError,AssertionError) as e:receipts['pyzx_refused']=str(e)
    result={'family':row['family'],'wires':n,'seed':row['seed'],'independent_inputs':len(ins),'r26_routes':r26,'new_routes':new,'external':external,'external_notes':receipts}
    for m in ('cx','depth'):
        other='depth' if m=='cx' else 'cx';key=lambda kv:(kv[1][m],kv[1][other],kv[1]['gates'])
        oldname,oldval=min(r26.items(),key=key);newname,newval=min({**r26,**new}.items(),key=key);extname,ext=min(external.items(),key=key)
        result[m]={'r26':oldval[m],'r26_route':oldname,'r28':newval[m],'r28_route':newname,'external':ext[m],'external_route':extname,'archived_r26':prior[m]['value'] if prior else None,'outcome_r26':'win' if newval[m]<oldval[m] else 'tie','outcome_external':'win' if newval[m]<ext[m] else 'tie' if newval[m]==ext[m] else 'loss'}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--panel',choices=('frozen','fresh','r26fresh'),default='frozen');p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int,default=100);a=p.parse_args()
    r26=json.load(gzip.open(ROOT/'benchmarks/reconciled_frame_r26/validation.json.gz','rt'));r22=json.load(gzip.open(ROOT/'benchmarks/joint_observable_r22/validation.json.gz','rt'))
    if a.panel=='frozen':panel=r22['cases'];prior=r26['full_unitary'];fresh=False
    elif a.panel=='r26fresh':
        panel=[{'family':name,'input_wires':n,'seed':20270513+137*i} for i,(name,n) in enumerate((('GHZ',7),('QFT',7),('QAOA',8),('hardware_ansatz',8),('random_clifford_t',8),('Grover',6),('coherent_repetition',10),('mixed_radix_arithmetic',8),('spin_dynamics',8),('dense_noncommuting',10)))];prior=r26['full_unitary_fresh'];fresh=True
    else:
        # Fixed fresh suite before execution: four new adversarial structures and four general families.
        panel=[{'family':name,'input_wires':n,'seed':918273+131*i} for i,(name,n) in enumerate((('dirty_star',12),('phase_cube',5),('affine_interleaved',8),('parity_lattice',8),('random_clifford_t',9),('hardware_ansatz',9),('QAOA',9),('dense_noncommuting',9)))];prior=[None]*len(panel);fresh=True
    rows=[]
    for i in range(a.start,min(len(panel),a.start+a.limit)):
        t=time.perf_counter();r=evaluate(panel[i],prior[i],fresh=fresh);rows.append(r)
        a.out.write_text(json.dumps({'panel':a.panel,'qiskit':qiskit.__version__,'rows':rows},separators=(',',':'),allow_nan=False)+'\n')
        print(i,r['family'],r.get('cx'),r.get('depth'),round(time.perf_counter()-t,2),flush=True)
