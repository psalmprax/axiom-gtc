"""Frozen observable R28 panel with exact terminal-parity absorption.
Also trim independent conventional routes as a stronger comparator, so this
simple generic measurement optimization is not credited as unique geometry.
"""
import argparse,collections,gzip,json,time
from pathlib import Path
from qiskit import QuantumCircuit,transpile
from qiskit.quantum_info import Statevector,Pauli as QPauli
from qiskit.transpiler import CouplingMap
from axiom_gtc.terminal_parity_readout import trim_terminal_readouts
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from axiom_gtc.commutation_frontier import frontier_candidates
from benchmark_native_observable_r26 import route_rows
from benchmark_joint_observable_r22 import Case,family,targets,primitive,gate_program,wire_cone,counts,qlabel,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_full_unitary_r23 import permute
from benchmark_segmented_affine_r23 import outcome
from benchmark_exact_partition_r24 import CONVENTIONAL,append_unique,group_of
ROOT=Path(__file__).resolve().parents[1]

def reconstruct(case,g,route):
    rd=tuple((case.obs[i],1) for i in g)
    if route=='full':
        q=case.qc.copy();chart=commuting_readout(case.n,rd)
        for op,*w in chart.gates:getattr(q,op.lower())(*w)
        return q,chart
    if route=='wire_cone':
        q=wire_cone(case.qc,tuple(case.obs[i] for i in g));chart=commuting_readout(case.n,rd)
        for op,*w in chart.gates:getattr(q,op.lower())(*w)
        return q,chart
    if route.startswith('r28_wide_'):
        body,rd,plan=route_rows(case,g,'r21_slice');chart=commuting_readout(case.n,rd);p=primitive(gate_program(case.n,tuple(body)+tuple(chart.gates)));new=frontier_candidates(case.n,p,window=96)[route[len('r28_wide_'):]]['program'];return native_circuit(case.n,new,'star_high'),chart
    if route.startswith('r28_'):
        base,k=route[len('r28_'):].split('__',1);p=route_rows(case,g,base)
        if p is None:return None
        body,rd,plan=p;chart=commuting_readout(case.n,rd);new=frontier_candidates(case.n,tuple(body)+tuple(chart.gates))[k]['program'];return native_circuit(case.n,new,'star_high'),chart
    style=None
    if route.startswith('native_'):
        route=route[len('native_'):]
        for s in ('star_high','star_low','tree_high'):
            if route.endswith('_'+s):route=route[:-len(s)-1];style=s;break
    p=route_rows(case,g,route)
    if p is None:return None
    body,rd,plan=p;chart=commuting_readout(case.n,rd)
    q=native_circuit(case.n,body,style) if style else gate_program(case.n,body)
    for op,*w in chart.gates:getattr(q,op.lower())(*w)
    return q,chart

def run(case,g,route):
    x=reconstruct(case,g,route)
    if x is None:return None
    q,chart=x;t=time.perf_counter();kw={'basis_gates':BASIS,'optimization_level':3,'seed_transpiler':case.seed}
    if case.line:kw.update(coupling_map=CouplingMap([[i,i+1] for i in range(case.n-1)]+[[i+1,i] for i in range(case.n-1)]),layout_method='trivial',initial_layout=list(range(case.n)))
    z=transpile(q,**kw);n=case.n;initial=list(z.layout.initial_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));final=list(z.layout.final_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));assert sorted(initial)==sorted(final)==list(range(n));
    rows=tuple((inst.operation.name.upper(),*[z.find_bit(v).index for v in inst.qubits],*[float(v) for v in inst.operation.params]) for inst in z.data)
    obs=tuple((sum(1<<final[i] for i in range(n) if mask>>i&1),sign) for mask,sign in zip(chart.z_masks,chart.signs))
    result=trim_terminal_readouts(n,rows,obs);b=QuantumCircuit(n)
    for op,*w in result.program:
        if op=='RZ':b.rz(w[1],w[0])
        else:getattr(b,op.lower())(*w)
    ts,refs,rrefs=case.references(g);expected=[]
    for bits,_,_,_ in ts:
        mask=0;sign=1
        for i in bits:mask^=result.parities[i][0];sign*=result.parities[i][1]
        expected.append((mask,sign))
    err=[]
    if n<=14:
        v=Statevector.from_instruction(b);err.extend(abs(s*float(v.expectation_value(QPauli(qlabel(n,0,m))).real)-r) for (m,s),r in zip(expected,refs))
        if case.reference_random is not None:
            v=Statevector(permute(case.init.data,initial)).evolve(b);err.extend(abs(s*float(v.expectation_value(QPauli(qlabel(n,0,m))).real)-r) for (m,s),r in zip(expected,rrefs))
    else:
        c=b.copy()
        for i,(m,s) in enumerate(expected):c.save_expectation_value(QPauli(qlabel(n,0,m)),list(range(n)),label=f'p{i}')
        res=case.sim.run(c).result();assert res.success;err.extend(abs(s*float(res.data(0)[f'p{i}'])-r) for i,((m,s),r) in enumerate(zip(expected,refs)))
    e=max(err,default=0)
    if e>1e-7:return {'refused':float(e),'route':route,'group':list(g)}
    return {**counts(b),'route':'r29_terminal_'+route,'group':list(g),'verified':True,'verified_products':len(err),'max_error':float(e),'removed':len(result.removed),'categories':dict(collections.Counter(v for i,v in result.removed)),'original_native':counts(z),'seconds':time.perf_counter()-t,'final_parities':result.parities}

def one(old,r23,r24,r25,r26,r28,wide=None):
    q=family(old['family'],old['input_wires'],old['seed']);case=Case(q,targets(q.num_qubits,old['seed']),old['seed'],line=old['line']);obs=case.obs;saved=collections.defaultdict(list)
    for v in old['all_routes']+r23['new_routes']+r24['new_route_receipts']+r24.get('refinement_receipts',[])+r25['new_receipts']+r26['new_receipts']+r28['new_receipts']:append_unique(saved[tuple(v['group'])],[v])
    if wide:
        for x in wide:
            for v in x['new_receipts']:append_unique(saved[tuple(v['group'])],[v])
            for m,k in [('cx','cx'),('depth','max_depth')]:
                s=r28['single'][x['index']][m];w=min([s['chosen'],*x['new_receipts']],key=lambda v:plan_score(v,m));s['chosen']=w;s['outcome']=outcome(w,s['base'],m)
    groups=collections.defaultdict(set)
    for i,s in enumerate(r28['single']):
        for m in ('cx','depth'):groups[(i,)].add(s[m]['chosen']['route'])
    for j in r28['joint'].values():
        for arm in ('exact_R28','exact_conventional'):
            for g,r in zip(j[arm]['groups'],j[arm]['routes']):groups[tuple(g)].add(r)
    added=[];controls=[];refused=[]
    for g,routes in sorted(groups.items()):
        # matched strengthened independent comparator. Wide full spin case
        # can be expensive; choose strongest existing conventional routes only.
        conventional=[v for v in saved[g] if v['route'] in CONVENTIONAL and v['verified']]
        base={min(conventional,key=lambda v:plan_score(v,m))['route'] for m in ('cx','depth')} if conventional else set()
        for route in sorted(routes|base):
            v=run(case,g,route)
            if v is None:continue
            if 'refused' in v:refused.append(v);continue
            (controls if route in CONVENTIONAL else added).append(v);append_unique(saved[g],[v])
    singles=[]
    for i,s0 in enumerate(r28['single']):
        row={}
        for m in ('cx','depth'):
            incumbent=s0[m]['chosen'];choice=min([incumbent,*[v for v in added if v['group']==[i]]],key=lambda v:plan_score(v,m));base=s0[m]['base'];strong=min([base,*[v for v in controls if v['group']==[i]]],key=lambda v:plan_score(v,m));row[m]={'chosen':choice,'base':base,'strengthened_base':strong,'outcome':outcome(choice,base,m),'vs_r28':outcome(choice,incumbent,m),'vs_strong':outcome(choice,strong,m)}
        singles.append(row)
    joint={}
    for m,previous in r28['joint'].items():
        cat={mask:[v for v in saved[group_of(mask)] if v['verified']] for mask in commuting_subsets(obs)}
        a=exact_partition(obs,cat,max_settings=previous['settings_budget'],objective=m);assert a['admitted'];best=a['best'];base=previous['exact_conventional'];assert plan_score(best,m)<=plan_score(previous['exact_R28'],m)
        strongcat={mask:[v for v in saved[group_of(mask)] if v['verified'] and (v['route'] in CONVENTIONAL or v['route'] in {c['route'] for c in controls})] for mask in commuting_subsets(obs)}
        b=exact_partition(obs,strongcat,max_settings=previous['settings_budget'],objective=m);assert b['admitted'];strong=b['best'];joint[m]={'settings_budget':previous['settings_budget'],'exact_R28':previous['exact_R28'],'exact_R29':best,'exact_conventional':base,'strengthened_conventional':strong,'outcome':outcome(best,base,m),'vs_strong':outcome(best,strong,m),'vs_r28':outcome(best,previous['exact_R28'],m)}
    return {'family':old['family'],'single':singles,'joint':joint,'added':added,'controls':controls,'refused':refused}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
    def load(f):return json.load(gzip.open(ROOT/'benchmarks'/f,'rt'))
    f=load('joint_observable_r22/validation.json.gz');r=load('segmented_affine_r23/validation.json.gz');s=load('exact_partition_r24/validation.json.gz');t=load('rolling_frame_r25/validation.json.gz');u=load('reconciled_frame_r26/validation.json.gz');v=load('affine_frontier_r28/observable.json.gz');w=load('affine_frontier_r28/wide-observable.json.gz')
    for i in range(len(f['cases'])):
        start=time.perf_counter();x=one(f['cases'][i],r['cases'][i],s['cases'][i],t['cases'][i],u['observable'][i],v['cases'][i],w['rows'] if i==21 else None);rows.append(x);a.out.write_text(json.dumps({'cases':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,x['family'],collections.Counter(s['cx']['outcome'] for s in x['single']),collections.Counter(s['depth']['outcome'] for s in x['single']),len(x['refused']),round(time.perf_counter()-start,2),flush=True)
