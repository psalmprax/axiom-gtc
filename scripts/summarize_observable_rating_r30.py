"""Independent R30 score on the unchanged R29/R25 frozen observable rubric."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'benchmarks/intrinsic_phase_rank_r30'
def tally(xs):return dict(collections.Counter(xs))
def summarize(data):
    rows=sorted(data['cases'],key=lambda r:r['case_index']);assert [r['case_index'] for r in rows]==list(range(24));single=[s for r in rows for s in r['single']];assert len(single)==144
    prev=json.loads((ROOT/'benchmarks/topological_modular_r29/summary.json').read_text())['observable'];components=dict(prev['components']);counts={m:tally(s[m]['outcome'] for s in single) for m in ('cx','depth')};joint={m:tally(r['joint'][m]['outcome'] for r in rows) for m in ('cx','depth')}
    components['single_observable_efficiency']=sum(w*(counts[m].get('win',0)+.5*counts[m].get('tie',0))/144 for m,w in (('cx',1.2),('depth',.8)));components['joint_readout']=.5+.5*joint['cx'].get('win',0)/24
    receipts=[v for r in rows for v in r['replayed']+r['added']];assert all(v['verified'] for v in receipts)
    results={'scope':'R30 independent recompile/replay on the unchanged frozen observable rubric; no new hardware/CI or memory credits','rating_revision':'R30','prior_rating':prev['strict_score'],'strict_score':sum(components.values()),'components':components,'single':counts,'joint':joint,'vs_R29':{m:tally(s[m]['vs_R29'] for s in single) for m in ('cx','depth')},'vs_strengthened_conventional':{m:tally(s[m]['vs_strong'] for s in single) for m in ('cx','depth')},'joint_vs_R29':{m:tally(r['joint'][m]['vs_R29'] for r in rows) for m in ('cx','depth')},'joint_vs_strengthened':{m:tally(r['joint'][m]['vs_strong'] for r in rows) for m in ('cx','depth')},'joint_metrics':{m:{arm:{k:sum(r['joint'][m][arm][k] for r in rows) for k in ('cx','max_depth','depth_sum','settings','total_gates')} for arm in ('exact_R29','exact_R30','exact_conventional','strengthened_conventional')} for m in ('cx','depth')},'replayed_incumbent_routes':sum(len(r['replayed']) for r in rows),'new_R30_route_receipts':sum(len(r['added']) for r in rows),'verified_product_receipts':sum(v['verified_products'] for v in receipts),'max_error':max(v['max_error'] for v in receipts),'refused_routes':sum(len(r['refused']) for r in rows),'source_programs_recompiled':sum(r['source_programs'] for r in rows),'sources_without_modular_component':sum(r['no_modular_angle'] for r in rows),'wide_cases':[{k:r[k] for k in ('case_index','family','source_programs')} for r in rows if r['case_index'] in (20,21)]}
    return results
if __name__=='__main__':print(json.dumps(summarize(json.load(gzip.open(D/'observable-rating.json.gz','rt'))),indent=2,allow_nan=False))
