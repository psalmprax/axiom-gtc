"""Reproducible summary of R29 measured results; keep old score rubric."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'benchmarks/topological_modular_r29'
def read(name):return json.load(gzip.open(D/(name+'.json.gz'),'rt'))
def outcome(a,b):return 'win' if a<b else 'tie' if a==b else 'loss'
def mean(v):return sum(v)/len(v)
def tally(x):return dict(collections.Counter(x))
def summary():
    p=read('phase')['rows'];assert len(p)==24;out={'scope':'separate exact phase grammar, constrained placement, full-unitary and observable metrics; synthetic noise only','phase':{'cases':len(p),'all_exact_t':all(r['t']['r29']==r['exact']['optimal_t'] for r in p),'enumerated_coset_members':sum(r['exact']['enumerated'] for r in p),'max_search_seconds':max(r['search_seconds'] for r in p),'metrics':{},'refused':sum(len(r['refused']) for r in p)}}
    for m in ('t','cx','depth'):
        out['phase']['metrics'][m]={**{k:sum(r[m][k] for r in p) for k in ('r28','r29','external')},'vs_r28':tally(outcome(r[m]['r29'],r[m]['r28']) for r in p),'vs_external':tally(outcome(r[m]['r29'],r[m]['external']) for r in p)}
    routes=[v for r in p for k in ('r28_routes','r29_routes','external') for v in r[k].values()];out['phase'].update(route_receipts=len(routes),max_matrix_error=max(v['max_error'] for v in routes))
    x=read('topology')['panel'];y=read('dynamic')['panel'];assert len(x)==len(y)==12;out['topology']={'cases':12,'metrics':{}}
    for m in ('cx','depth','risk_proxy'):
        out['topology']['metrics'][m]={'external':sum(r[m]['external'] for r in x),'r28':sum(r[m]['r28'] for r in x),'fixed_r29':sum(r[m]['fixed_r29'] for r in y),'r29':sum(r[m]['combined'] for r in y),'vs_r28':tally(outcome(r[m]['combined'],r[m]['r28']) for r in y)}
    rr=[v for r in x for k in ('external','r28_routes','r29_routes') for v in r[k].values()]+[v for r in y for v in r['routes'].values()];out['topology'].update(route_receipts=len(rr),input_replay_receipts=sum(v['checks'] for v in rr),max_error=max(v['max_error'] for v in rr),refused=sum(len(r['refused']) for r in x+y))
    out['full_unitary']={}
    for panel in ('frozen','r26fresh','fresh'):
        rows=read('closure-'+panel)['rows'];out['full_unitary'][panel]={'cases':len(rows),'metrics':{m:{**{k:sum(r[m][k] for r in rows) for k in ('r28','r29','external')},'vs_r28':tally(outcome(r[m]['r29'],r[m]['r28']) for r in rows)} for m in ('cx','depth')},'new_routes':sum(len(r['new_routes']) for r in rows),'refused':sum(len(r['refused']) for r in rows),'max_error':max((v['l2_error_up_to_global_phase'] for r in rows for v in r['new_routes'].values()),default=0)}
    obs=read('observable')['cases'];assert len(obs)==24;s=[s for r in obs for s in r['single']];assert len(s)==144
    old=json.loads((ROOT/'benchmarks/affine_frontier_r28/summary.json').read_text())['observable'];components=dict(old['components']);counts={m:tally(r[m]['outcome'] for r in s) for m in ('cx','depth')};joint={m:tally(r['joint'][m]['outcome'] for r in obs) for m in ('cx','depth')}
    components['single_observable_efficiency']=sum(w*(counts[m].get('win',0)+.5*counts[m].get('tie',0))/144 for m,w in (('cx',1.2),('depth',.8)));components['joint_readout']=.5+.5*joint['cx'].get('win',0)/24
    receipt=[v for r in obs for v in r['added']+r['controls']];out['observable']={'strict_score':sum(components.values()),'prior_score':old['strict_score'],'components':components,'single':counts,'vs_r28':{m:tally(r[m]['vs_r28'] for r in s) for m in ('cx','depth')},'vs_strengthened_conventional':{m:tally(r[m]['vs_strong'] for r in s) for m in ('cx','depth')},'joint':joint,'joint_vs_strengthened':{m:tally(r['joint'][m]['vs_strong'] for r in obs) for m in ('cx','depth')},'joint_metrics':{m:{k:{v:sum(r['joint'][m][k][v] for r in obs) for v in ('cx','max_depth','depth_sum','settings','total_gates')} for k in ('exact_R28','exact_R29','strengthened_conventional')} for m in ('cx','depth')},'route_receipts':len(receipt),'product_checks':sum(v['verified_products'] for v in receipt),'max_error':max(v['max_error'] for v in receipt),'removed_gate_occurrences':sum(v['removed'] for v in receipt),'refused':sum(len(r['refused']) for r in obs)}
    noise=read('noise')['rows'];assert len(noise)==8;out['noise']={}
    for profile in ('calibrated','shifted','uniform'):
        a=[r['fidelity'][profile]['R28'] for r in noise];b=[r['fidelity'][profile]['R29'] for r in noise];out['noise'][profile]={'R28':mean(a),'R29':mean(b),'outcomes':tally('win' if y>x+1e-10 else 'loss' if y<x-1e-10 else 'tie' for x,y in zip(a,b))}
    out['wide_phase']=read('wide-phase')['rows'];return out
if __name__=='__main__':print(json.dumps(summary(),indent=2,allow_nan=False))
