"""Combine independently checked R31 routes with the complete frozen catalog."""
import argparse,collections,gzip,json
from pathlib import Path
from axiom_gtc.joint_observable_compiler import plan_score
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from benchmark_exact_partition_r24 import append_unique,group_of
from benchmark_segmented_affine_r23 import outcome
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'benchmarks';D=B/'open_symplectic_r31'
def read(rel):return json.load(gzip.open(B/rel,'rt'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--parts',nargs='+',required=True);p.add_argument('--cap',type=Path);a=p.parse_args()
    f=read('joint_observable_r22/validation.json.gz')['cases'];r=read('segmented_affine_r23/validation.json.gz')['cases'];s=read('exact_partition_r24/validation.json.gz')['cases'];t=read('rolling_frame_r25/validation.json.gz')['cases'];u=read('reconciled_frame_r26/validation.json.gz')['observable'];v=read('affine_frontier_r28/observable.json.gz')['cases'];w=read('affine_frontier_r28/wide-observable.json.gz')['rows'];x=read('topological_modular_r29/observable.json.gz')['cases'];z=read('intrinsic_phase_rank_r30/observable-rating.json.gz')['cases']
    parts=collections.defaultdict(list)
    for path in a.parts:
        for c in json.load(open(path))['cases']:parts[c['case_index']].append(c)
    assert set(parts)==set(range(24)) and all(len(p)>=2 for p in parts.values())
    rows=[]
    for i,old in enumerate(z):
        cat=collections.defaultdict(list);obs=tuple(map(tuple,f[i]['observables']))
        prior=f[i]['all_routes']+r[i]['new_routes']+s[i]['new_route_receipts']+s[i].get('refinement_receipts',[])+t[i]['new_receipts']+u[i]['new_receipts']+v[i]['new_receipts']+x[i]['added']+x[i]['controls']+old['added']+old['replayed']
        if i==21:prior += [q for k in w for q in k['new_receipts']]
        for q in prior:append_unique(cat[tuple(q['group'])],[q])
        added=[];refused=[]
        for p in parts[i]:
            for q in p['added']:
                assert q['verified'];added.append(q);append_unique(cat[tuple(q['group'])],[q])
            refused.extend(p['refused'])
        singles=[]
        for j,s0 in enumerate(old['single']):
            row={}
            for m in ('cx','depth'):
                old1=s0[m]['chosen'];choice=min([old1,*[q for q in added if q['group']==[j]]],key=lambda q:plan_score(q,m))
                row[m]={'chosen':choice,'base':s0[m]['base'],'strengthened_base':s0[m]['strengthened_base'],'outcome':outcome(choice,s0[m]['base'],m),'vs_R30':outcome(choice,old1,m),'vs_strong':outcome(choice,s0[m]['strengthened_base'],m)}
            singles.append(row)
        joint={}
        for m,p in old['joint'].items():
            options={mask:[q for q in cat[group_of(mask)] if q['verified']] for mask in commuting_subsets(obs)}
            res=exact_partition(obs,options,max_settings=p['settings_budget'],objective=m);assert res['admitted'];best=res['best'];old1=p['exact_R30'];assert plan_score(best,m)<=plan_score(old1,m)
            joint[m]={'settings_budget':p['settings_budget'],'exact_R30':old1,'exact_R31':best,'exact_conventional':p['exact_conventional'],'strengthened_conventional':p['strengthened_conventional'],'outcome':outcome(best,p['exact_conventional'],m),'vs_R30':outcome(best,old1,m),'vs_strong':outcome(best,p['strengthened_conventional'],m)}
        rows.append({'case_index':i,'family':old['family'],'single':singles,'joint':joint,'added':added,'refused':refused,'attempts':sum(q['attempts'] for q in parts[i])})
    D.mkdir(exist_ok=True);data=json.dumps({'cases':rows},separators=(',',':'),allow_nan=False).encode();(D/'validation.json.gz').write_bytes(gzip.compress(data,mtime=0))
    c=json.load(open(a.cap))['cases'] if a.cap else [];assert all(q['reference_contained'] for q in c)
    if a.cap:(D/'cap.json.gz').write_bytes(gzip.compress(json.dumps({'cases':c},sort_keys=True,allow_nan=False).encode(),mtime=0))
    n=sum(q['admitted'] for q in c);old=json.load(open(B/'intrinsic_phase_rank_r30/observable-rating-summary.json'));com=dict(old['components']);ss=[s for r in rows for s in r['single']];tally=lambda it:dict(collections.Counter(it));cnt={m:tally(s[m]['outcome'] for s in ss) for m in ('cx','depth')};jcnt={m:tally(r['joint'][m]['outcome'] for r in rows) for m in ('cx','depth')}
    com['single_observable_efficiency']=sum(w*(cnt[m].get('win',0)+.5*cnt[m].get('tie',0))/144 for m,w in (('cx',1.2),('depth',.8)));com['joint_readout']=.5+.5*jcnt['cx'].get('win',0)/24;com['scalability']=.5+.5*(29+n)/36
    metrics={}
    for m in ('cx','depth'):
        k='cx' if m=='cx' else 'max_depth';metrics[m]={'single_R30':sum(q['single'][j][m]['chosen'][k] for q in z for j in range(len(q['single']))),'single_R31':sum(q[m]['chosen'][k] for q in ss),'joint_R30':sum(q['joint'][m]['exact_R30'][k] for q in rows),'joint_R31':sum(q['joint'][m]['exact_R31'][k] for q in rows)}
    summary={'rating_revision':'R31','scope':'unchanged R30 frozen benchmark, independent native readouts; cap credit only for verified formerly refused cases','prior_rating':old['strict_score'],'strict_score':sum(com.values()),'components':com,'single':cnt,'joint':jcnt,'vs_R30':{m:tally(s[m]['vs_R30'] for s in ss) for m in ('cx','depth')},'joint_vs_R30':{m:tally(r['joint'][m]['vs_R30'] for r in rows) for m in ('cx','depth')},'metrics':metrics,'new_route_receipts':sum(len(q['added']) for q in rows),'verified_product_receipts':sum(v['verified_products'] for q in rows for v in q['added']),'max_error':max(v['max_error'] for q in rows for v in q['added']),'refused_routes':sum(len(q['refused']) for q in rows),'cap_attempts':len(c),'new_cap_admissions':n,'hard_cap_admitted':29+n,'settings':sum(q['joint']['cx']['exact_R31']['settings'] for q in rows)}
    (D/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
