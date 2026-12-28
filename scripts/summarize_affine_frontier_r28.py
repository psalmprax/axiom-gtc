"""Summarize R28 and preserve the original R26 scoring rubric."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'benchmarks/affine_frontier_r28'
def load(name):return json.load(gzip.open(D/(name+'.json.gz'),'rt'))
def outcome(a,b):return 'win' if a<b else 'tie' if a==b else 'loss'
def mean(v):return sum(v)/len(v)
def summarize():
    out={'scope':'exact projective full-unitary; frozen observable rubric unchanged; no hardware claim','panels':{}}
    for panel in ('frozen','r26fresh','fresh'):
        x=load(panel);g=load('geometry-'+panel);rows=[r for r in x['rows'] if 'cx' in r];gs=g['rows'];assert len(rows)==len(gs)
        stats={'programs':len(rows),'metrics':{},'geometry_refused_routes':sum(len(z.get('refused_routes',{})) for z in gs)}
        for m in ('cx','depth'):
            vals=[(r[m]['r26'],r[m]['external'],z[m]['combined']) for r,z in zip(rows,gs)];assert all(a>=c for a,b,c in vals)
            if panel!='fresh':assert all(r[m]['r26']==r[m]['archived_r26'] for r in rows)
            stats['metrics'][m]={'R26':sum(a for a,b,c in vals),'external':sum(b for a,b,c in vals),'R28':sum(c for a,b,c in vals),'wins_ties_losses_vs_R26':dict(collections.Counter(outcome(c,a) for a,b,c in vals)),'wins_ties_losses_vs_external':dict(collections.Counter(outcome(c,b) for a,b,c in vals))}
        receipt=[v for r in rows for k in ('r26_routes','new_routes','external') for v in r[k].values()]+[v for r in gs for v in r['new_routes'].values()]
        stats['route_receipts']=len(receipt);stats['input_replay_receipts']=sum(v['verified_inputs'] for v in receipt);stats['max_error']=max(v['l2_error_up_to_global_phase'] for v in receipt)
        out['panels'][panel]=stats
    obs=load('observable')['cases'];assert len(obs)==24
    old=json.loads((ROOT/'benchmarks/reconciled_frame_r26/summary.json').read_text());c=dict(old['components'])
    wide_obs=load('wide-observable')['rows'];assert len(wide_obs)==6 and obs[21]['family']=='spin_dynamics'
    for row in wide_obs:
        s=obs[21]['single'][row['index']]
        for m,key in (('cx','cx'),('depth','max_depth')):
            vals=[s[m]['chosen'],*row['new_receipts']];best=min(vals,key=lambda v:v[key]);s[m]['chosen']=best;s[m]['outcome']=outcome(best[key],s[m]['base'][key])
    single=[s for r in obs for s in r['single']];assert len(single)==144
    counts={m:dict(collections.Counter(s[m]['outcome'] for s in single)) for m in ('cx','depth')}
    joint={m:dict(collections.Counter(r['joint'][m]['outcome'] for r in obs)) for m in ('cx','depth')}
    c['single_observable_efficiency']=sum(w*(counts[m].get('win',0)+.5*counts[m].get('tie',0))/144 for m,w in (('cx',1.2),('depth',.8)))
    c['joint_readout']=.5+.5*joint['cx'].get('win',0)/24
    new=[v for r in obs for v in r['new_receipts']]+[v for r in wide_obs for v in r['new_receipts']]
    out['observable']={'strict_score':sum(c.values()),'prior_score':old['strict_score'],'components':c,'single':counts,'joint':joint,'joint_metrics':{m:{arm:{k:sum(r['joint'][m][arm][k] for r in obs) for k in ('cx','max_depth','depth_sum','settings','total_gates')} for arm in ('frozen_R26','exact_R28','exact_conventional')} for m in ('cx','depth')},'new_route_receipts':len(new),'verified_products':sum(v['verified_products'] for v in new),'max_error':max(v['max_error'] for v in new),'refused_routes':sum(len(r['refused']) for r in obs)+sum(len(r['refused']) for r in wide_obs),'wide_extension':wide_obs}
    wide=load('wide')['rows'];wide_ctrl=load('wide-controls')['rows'];out['wide']={'routes':wide,'stronger_controls':wide_ctrl}
    noise=load('noise')['rows'];out['noise']={}
    for i,p in enumerate(noise[0]['profiles']):
        k=p['profile']+'_'+str(p['p']);arms={m:mean([r['profiles'][i]['fidelity'][m] for r in noise]) for m in ('r26_cx','r26_depth','r28_cx','r28_depth')};out['noise'][k]=arms
        for m in ('cx','depth'):
            d=[r['profiles'][i]['fidelity']['r28_'+m]-r['profiles'][i]['fidelity']['r26_'+m] for r in noise];arms[m+'_outcomes']=dict(collections.Counter('win' if v>1e-10 else 'loss' if v< -1e-10 else 'tie' for v in d))
    return out
if __name__=='__main__':print(json.dumps(summarize(),indent=2,allow_nan=False))
