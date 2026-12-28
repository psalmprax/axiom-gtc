"""Frozen observable rubric: recompile tied single readouts and incumbent
joint groups with exact R28 unitary transformations including readout chart.
Previously verified routes remain available; settings budgets unchanged.
"""
import argparse,collections,gzip,json,time
from pathlib import Path
from axiom_gtc.commutation_frontier import frontier_candidates
from axiom_gtc.reconciled_full_unitary import _proxy
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from benchmark_native_observable_r26 import route_rows
from benchmark_joint_observable_r22 import Case,family,targets
from benchmark_rolling_frame_r25 import verify
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_segmented_affine_r23 import outcome
from benchmark_exact_partition_r24 import CONVENTIONAL,append_unique,group_of
ROOT=Path(__file__).resolve().parents[1]

def base_name(route):
    if route.startswith('native_'):
        route=route[len('native_'):]
        for suffix in ('_star_high','_star_low','_tree_high'):
            if route.endswith(suffix):return route[:-len(suffix)]
    return route

def one(old,r23,r24,r25,r26):
    q=family(old['family'],old['input_wires'],old['seed']);case=Case(q,targets(q.num_qubits,old['seed']),old['seed'],line=old['line']);obs=case.obs
    saved=collections.defaultdict(list)
    for v in old['all_routes']+r23['new_routes']+r24['new_route_receipts']+r24.get('refinement_receipts',[])+r25['new_receipts']+r26['new_receipts']:append_unique(saved[tuple(v['group'])],[v])
    added=[];refused=[]
    if case.n<=12:
        selected=collections.defaultdict(set)
        for i,s in enumerate(r26['single']):
            if any(s[m]['outcome']=='tie' for m in ('cx','depth')):
                for m in ('cx','depth'):selected[(i,)].add(base_name(s[m]['chosen']['route']))
                selected[(i,)].add('operator_cone')
        for j in r26['joint'].values():
            for g,r in zip(j['exact_R26']['groups'],j['exact_R26']['routes']):selected[tuple(g)].add(base_name(r))
        for group,names in sorted(selected.items()):
            for route in sorted(names):
                p=route_rows(case,group,route)
                if p is None:continue
                rows,rd,plan=p;chart=commuting_readout(case.n,rd);program=tuple(rows)+tuple(chart.gates)
                candidates=frontier_candidates(case.n,program);ranked=set()
                for m in ('cx','depth'):
                    ranked.update(sorted(candidates,key=lambda k:_proxy(candidates[k]['program'],m))[:2])
                seen=set()
                for k in sorted(ranked):
                    new=candidates[k]['program']
                    if new==program or new in seen:continue
                    seen.add(new);c=native_circuit(case.n,new,'star_high');name='r28_'+route+'__'+k
                    try:receipt=verify(case,group,name,c,chart,plan)
                    except AssertionError as e:refused.append({'route':name,'group':group,'error':str(e)});continue
                    added.append(receipt);append_unique(saved[group],[receipt])
    single=[];joint={}
    for i,prev in enumerate(r26['single']):
        raw=[v for v in saved[(i,)] if v['route'] not in CONVENTIONAL];s={}
        for m in ('cx','depth'):
            b=prev[m]['base'];w=min(raw,key=lambda v:plan_score(v,m));assert plan_score(w,m)<=plan_score(prev[m]['chosen'],m)
            s[m]={'base':b,'chosen':w,'outcome':outcome(w,b,m),'vs_r26':outcome(w,prev[m]['chosen'],m)}
            controls=[v for v in r26['native_controls'] if v['group']==[i]]
            if controls:s[m]['vs_native_control']=outcome(w,min([b,*controls],key=lambda v:plan_score(v,m)),m)
        single.append(s)
    for m,prev in r26['joint'].items():
        cat={mask:[v for v in saved[group_of(mask)] if v['verified']] for mask in commuting_subsets(obs)}
        a=exact_partition(obs,cat,max_settings=prev['settings_budget'],objective=m);assert a['admitted'];best=a['best'];base=prev['exact_conventional'];assert plan_score(best,m)<=plan_score(prev['exact_R26'],m)
        joint[m]={'settings_budget':prev['settings_budget'],'exact_conventional':base,'exact_R28':best,'frozen_R26':prev['exact_R26'],'outcome':outcome(best,base,m),'vs_r26':outcome(best,prev['exact_R26'],m)}
    return {'family':old['family'],'single':single,'joint':joint,'new_receipts':added,'refused':refused}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();f=json.load(gzip.open(ROOT/'benchmarks/joint_observable_r22/validation.json.gz','rt'));r=json.load(gzip.open(ROOT/'benchmarks/segmented_affine_r23/validation.json.gz','rt'));s=json.load(gzip.open(ROOT/'benchmarks/exact_partition_r24/validation.json.gz','rt'));t=json.load(gzip.open(ROOT/'benchmarks/rolling_frame_r25/validation.json.gz','rt'));u=json.load(gzip.open(ROOT/'benchmarks/reconciled_frame_r26/validation.json.gz','rt'));rows=[]
    for i in range(len(f['cases'])):
        start=time.perf_counter();x=one(f['cases'][i],r['cases'][i],s['cases'][i],t['cases'][i],u['observable'][i]);rows.append(x);a.out.write_text(json.dumps({'cases':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,x['family'],collections.Counter(s['cx']['outcome'] for s in x['single']),collections.Counter(s['depth']['outcome'] for s in x['single']),len(x['new_receipts']),len(x['refused']),round(time.perf_counter()-start,2),flush=True)
