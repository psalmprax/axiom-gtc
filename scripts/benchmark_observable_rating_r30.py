"""Re-evaluate the exact frozen R29 observable rubric with R30 synthesis.

Every selected incumbent single/joint route is reconstructed and replayed.
R30 affine intrinsic synthesis is applied to those exact signed primitives;
extra bounded symplectic search targets tied CX readouts with exact pi/4
phases. The old route is always a valid candidate; all admitted new routes
are independently replayed after native compilation and terminal parity trim.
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
from axiom_gtc.intrinsic_symplectic_r30 import intrinsic_affine_candidates,intrinsic_symplectic_candidates
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.modular_phase_geometry import _split
from axiom_gtc.reconciled_full_unitary import _proxy
from benchmark_native_observable_r26 import route_rows
from benchmark_terminal_readout_r29 import reconstruct
from benchmark_joint_observable_r22 import Case,family,targets,primitive,gate_program,wire_cone,counts,qlabel,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_full_unitary_r23 import permute
from benchmark_segmented_affine_r23 import outcome
from benchmark_exact_partition_r24 import CONVENTIONAL,append_unique,group_of
ROOT=Path(__file__).resolve().parents[1]

def base_route(route):return route[len('r29_terminal_'):] if route.startswith('r29_terminal_') else route

def signed_rows(case,g,route):
    route=base_route(route);rd=tuple((case.obs[i],1) for i in g)
    if route in ('full','wire_cone'):
        q=case.qc.copy() if route=='full' else wire_cone(case.qc,tuple(case.obs[i] for i in g));chart=commuting_readout(case.n,rd)
        return tuple(primitive(q))+tuple(chart.gates),chart
    if route.startswith('r28_wide_'):
        body,rd,plan=route_rows(case,g,'r21_slice');chart=commuting_readout(case.n,rd);p=primitive(gate_program(case.n,tuple(body)+tuple(chart.gates)));new=frontier_candidates(case.n,p,window=96)[route[len('r28_wide_'):]]['program'];return new,chart
    if route.startswith('r28_'):
        base,k=route[len('r28_'):].split('__',1);p=route_rows(case,g,base)
        if p is None:return None
        body,rd,plan=p;chart=commuting_readout(case.n,rd);new=frontier_candidates(case.n,tuple(body)+tuple(chart.gates))[k]['program'];return new,chart
    if route.startswith('native_'):
        route=route[len('native_'):]
        for s in ('star_high','star_low','tree_high'):
            if route.endswith('_'+s):route=route[:-len(s)-1];break
    p=route_rows(case,g,route)
    if p is None:return None
    body,rd,plan=p;chart=commuting_readout(case.n,rd);return tuple(body)+tuple(chart.gates),chart


def evaluate(case,g,route,q,chart,*,trim):
    t=time.perf_counter();kw={'basis_gates':BASIS,'optimization_level':3,'seed_transpiler':case.seed}
    if case.line:kw.update(coupling_map=CouplingMap([[i,i+1] for i in range(case.n-1)]+[[i+1,i] for i in range(case.n-1)]),layout_method='trivial',initial_layout=list(range(case.n)))
    z=transpile(q,**kw);n=case.n;initial=list(z.layout.initial_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));final=list(z.layout.final_index_layout(filter_ancillas=True)) if z.layout is not None else list(range(n));assert sorted(initial)==sorted(final)==list(range(n));
    obs=tuple((sum(1<<final[i] for i in range(n) if mask>>i&1),sign) for mask,sign in zip(chart.z_masks,chart.signs))
    if trim:
        rows=tuple((inst.operation.name.upper(),*[z.find_bit(v).index for v in inst.qubits],*[float(v) for v in inst.operation.params]) for inst in z.data);result=trim_terminal_readouts(n,rows,obs);b=QuantumCircuit(n)
        for op,*w in result.program:
            if op=='RZ':b.rz(w[1],w[0])
            else:getattr(b,op.lower())(*w)
        parities=result.parities;removed=len(result.removed)
    else:b=z;parities=obs;removed=0
    ts,refs,rrefs=case.references(g);expected=[]
    for bits,_,_,_ in ts:
        mask=0;sign=1
        for i in bits:mask^=parities[i][0];sign*=parities[i][1]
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
    return {**counts(b),'route':route,'group':list(g),'verified':True,'verified_products':len(err),'max_error':float(e),'removed':removed,'seconds':time.perf_counter()-t,'final_parities':parities}


def one(o,r23,r24,r25,r26,r28,r29,wide=None):
    q=family(o['family'],o['input_wires'],o['seed']);case=Case(q,targets(q.num_qubits,o['seed']),o['seed'],line=o['line']);obs=case.obs;saved=collections.defaultdict(list)
    for v in o['all_routes']+r23['new_routes']+r24['new_route_receipts']+r24.get('refinement_receipts',[])+r25['new_receipts']+r26['new_receipts']+r28['new_receipts']+r29['added']+r29['controls']:append_unique(saved[tuple(v['group'])],[v])
    if wide:
        for x in wide:
            for v in x['new_receipts']:append_unique(saved[tuple(v['group'])],[v])
    groups=collections.defaultdict(set);tied=set();old_routes={}
    for i,s in enumerate(r29['single']):
        if s['cx']['outcome']=='tie' and s['cx']['chosen']['cx']>0:tied.add((i,))
        for m in ('cx','depth'):groups[(i,)].add(s[m]['chosen']['route']);old_routes[((i,),s[m]['chosen']['route'])]=s[m]['chosen']
    for j in r29['joint'].values():
        for arm in ('exact_R29',):
            for g,r in zip(j[arm]['groups'],j[arm]['routes']):
                g=tuple(g);groups[g].add(r)
                prior=[v for v in saved[g] if v['route']==r]
                if prior:old_routes[(g,r)]=prior[0]
    added=[];replayed=[];refused=[];attempts=0;new_by_group=collections.defaultdict(list);replay_by_key={};nonmodular=0
    def replay(g,route):
        key=(g,route)
        if key in replay_by_key:return replay_by_key[key]
        rr=reconstruct(case,g,base_route(route))
        if rr is None:raise ArithmeticError('unable to reconstruct incumbent '+route)
        c,chart=rr;v=evaluate(case,g,route,c,chart,trim=route.startswith('r29_terminal_'))
        if 'refused' in v:raise ArithmeticError('incumbent replay failed '+str(v))
        replay_by_key[key]=v;replayed.append(v)
        old=old_routes.get(key)
        if old is not None and (v['cx'],v['max_depth'])!=(old['cx'],old['max_depth']):
            raise ArithmeticError('incumbent resource mismatch '+str((o['family'],g,route,v['cx'],v['max_depth'],old['cx'],old['max_depth'])))
        return v
    for g,routes in sorted(groups.items()):
        seen=set()
        for route in sorted(routes):
            replay(g,route);src=signed_rows(case,g,route)
            if src is None:raise ArithmeticError('unable to recover signed primitives')
            p,chart=src;p=tuple(p)
            if p in seen:continue
            seen.add(p);attempts+=1
            dyadic=sum(bool(_split(v[3] if isinstance(v[3],A) else A.radians(v[3]))[0]) for v in p if v[0]=='R')
            if dyadic==0:nonmodular+=1
            # Exact rank route tests on all source programs; small readout
            # ties also receive a bounded transported symplectic search.
            candidates=intrinsic_affine_candidates(case.n,p,block_cap=96,state_cap=1<<18)
            if g in tied and dyadic>=3 and case.n<=12:candidates.update(intrinsic_symplectic_candidates(case.n,p,windows=(48,),state_cap=1<<18))
            ranked=set()
            for m in ('cx','depth'):ranked.update(sorted(candidates,key=lambda k:_proxy(candidates[k]['program'],m))[:2])
            tested=set()
            for k in sorted(ranked):
                r=candidates[k];v=r['program']
                if v==p or v in tested:continue
                tested.add(v);name='r30_terminal_'+base_route(route)+'__'+k
                c=native_circuit(case.n,v,'star_high');receipt=evaluate(case,g,name,c,chart,trim=True)
                if 'refused' in receipt:refused.append(receipt);continue
                receipt['intrinsic_certificates']=len(r['certificates']);added.append(receipt);new_by_group[g].append(receipt);append_unique(saved[g],[receipt])
    singles=[]
    for i,s0 in enumerate(r29['single']):
        row={}
        for m in ('cx','depth'):
            incumbent=replay((i,),s0[m]['chosen']['route']);choice=min([incumbent,*new_by_group[(i,)]],key=lambda v:plan_score(v,m));base=s0[m]['base'];strong=s0[m]['strengthened_base'];row[m]={'chosen':choice,'base':base,'strengthened_base':strong,'outcome':outcome(choice,base,m),'vs_R29':outcome(choice,incumbent,m),'vs_strong':outcome(choice,strong,m)}
        singles.append(row)
    joint={}
    newnames={v['route'] for v in added}
    for m,previous in r29['joint'].items():
        cat={mask:[v for v in saved[group_of(mask)] if v['verified']] for mask in commuting_subsets(obs)}
        a=exact_partition(obs,cat,max_settings=previous['settings_budget'],objective=m);assert a['admitted'];best=a['best'];base=previous['exact_conventional'];strong=previous['strengthened_conventional'];assert plan_score(best,m)<=plan_score(previous['exact_R29'],m)
        for g,route in zip(best['groups'],best['routes']):
            if route not in newnames:replay(tuple(g),route)
        joint[m]={'settings_budget':previous['settings_budget'],'exact_R29':previous['exact_R29'],'exact_R30':best,'exact_conventional':base,'strengthened_conventional':strong,'outcome':outcome(best,base,m),'vs_strong':outcome(best,strong,m),'vs_R29':outcome(best,previous['exact_R29'],m)}
    return {'family':o['family'],'single':singles,'joint':joint,'added':added,'replayed':replayed,'refused':refused,'source_programs':attempts,'no_modular_angle':nonmodular}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int,default=24);a=p.parse_args();rows=[]
    def load(f):return json.load(gzip.open(ROOT/'benchmarks'/f,'rt'))
    f=load('joint_observable_r22/validation.json.gz');r=load('segmented_affine_r23/validation.json.gz');s=load('exact_partition_r24/validation.json.gz');t=load('rolling_frame_r25/validation.json.gz');u=load('reconciled_frame_r26/validation.json.gz');v=load('affine_frontier_r28/observable.json.gz');w=load('affine_frontier_r28/wide-observable.json.gz');x=load('topological_modular_r29/observable.json.gz')
    for i in range(a.start,min(len(f['cases']),a.start+a.limit)):
        start=time.perf_counter();z=one(f['cases'][i],r['cases'][i],s['cases'][i],t['cases'][i],u['observable'][i],v['cases'][i],x['cases'][i],w['rows'] if i==21 else None);z['case_index']=i;rows.append(z);a.out.write_text(json.dumps({'cases':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,z['family'],collections.Counter(s['cx']['outcome'] for s in z['single']),collections.Counter(s['depth']['outcome'] for s in z['single']),len(z['added']),len(z['replayed']),len(z['refused']),round(time.perf_counter()-start,2),flush=True)
