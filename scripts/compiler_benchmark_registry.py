"""Canonical R30 incumbent assembled from immutable measured receipts.

The incumbent is per workload and per objective, not an assertion that one
circuit minimizes every metric. Inherited R29 records remain explicitly
labeled; the frozen observable score is not a new R30 evaluation.
"""
from pathlib import Path
import argparse,gzip,hashlib,json,math
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'benchmarks';DEST=B/'CURRENT_COMPILER_BENCHMARK.json'
R29='6e2944869aa9b8500101250e3558d963b82c12de';R30='297dd5df8c47f64ce8800eaef71074ab50116791'


def generate():
    hashes={}
    def read(rel):
        data=(B/rel).read_bytes();hashes[rel]=hashlib.sha256(data).hexdigest();return json.loads(gzip.decompress(data) if rel.endswith('.gz') else data)
    def metric(old,new):
        if isinstance(new,bool) or not isinstance(new,(int,float)) or not math.isfinite(new):raise ValueError('invalid metric')
        if old is not None and new>old:raise ValueError(f'incumbent regression {old} -> {new}')
        return {'value':new,'source_revision':'R30' if old is None or new<old else 'R29','historical_R29':old}
    def case_id(r):return f"{r['family']}:{r['wires']}:{r['seed']}"
    ordinary=read('intrinsic_phase_rank_r30/incumbents.json.gz')['rows'];updated={(r['panel'],case_id(r)):r for r in ordinary};used=set();general=[]
    for panel in ('frozen','r26fresh','fresh'):
        for r in read(f'topological_modular_r29/closure-{panel}.json.gz')['rows']:
            ident=f'{panel}:{case_id(r)}';key=(panel,case_id(r));v=updated.get(key)
            if v:used.add(key)
            values={}
            for m in ('cx','depth'):
                before=r[m]['r29'];after=v[m]['R30'] if v else before
                if v and v[m]['R29']!=before:raise ValueError('incompatible baseline')
                values[m]=metric(before,after)
            general.append({'id':ident,'metrics':values,'R30_replayed':v is not None})
    if len(used)!=len(updated) or len(general)!=40:raise ValueError('incomplete general panel')
    obs=read('topological_modular_r29/observable.json.gz')['cases'];rated=read('intrinsic_phase_rank_r30/observable-rating.json.gz')['cases'];single=[];joint=[]
    if len(obs)!=len(rated):raise ValueError('incomplete R30 observable replay')
    for i,(r,z) in enumerate(zip(obs,rated)):
        if z['case_index']!=i or z['family']!=r['family']:raise ValueError('observable identity mismatch')
        for j,(s,v) in enumerate(zip(r['single'],z['single'])):
            single.append({'id':f'{i}:{r["family"]}:{j}','metrics':{m:metric(s[m]['chosen'][k],v[m]['chosen'][k]) for m,k in [('cx','cx'),('depth','max_depth')]},'R30_replayed':True})
        joint.append({'id':f'{i}:{r["family"]}','metrics':{m:metric(r['joint'][m]['exact_R29'][k],z['joint'][m]['exact_R30'][k]) for m,k in [('cx','cx'),('depth','max_depth')]},'settings_budget':r['joint']['cx']['settings_budget'],'R30_replayed':True})
    assert len(single)==144 and len(joint)==24
    topology=[]
    for r in read('topological_modular_r29/dynamic.json.gz')['panel']:
        topology.append({'id':f'{case_id(r)}:{r["topology"]}','metrics':{m:metric(r[m]['combined'],r[m]['combined']) for m in ('cx','depth','risk_proxy')}})
    phase=[]
    for r in read('intrinsic_phase_rank_r30/replay.json.gz')['rows']:
        assert r['old_exact_t']==r['new_exact_t']
        phase.append({'id':f'{r["wires"]}:{r["seed"]}:{r["kind"]}','metrics':{m:metric(r['metrics'][m]['R29'],r['metrics'][m]['R30']) for m in ('t','cx','depth')},'exact_t':r['new_exact_t'],'exact_proof_replayed':True})
    intrinsic=[];obstruction=read('intrinsic_phase_rank_r30/obstruction.json.gz')['rows'][0]
    for r in read('intrinsic_phase_rank_r30/intrinsic.json.gz')['rows']:
        proof=r['intrinsic'];ext=(r['wires']==12 and r['kind']=='refusal');cert=obstruction['proof'] if ext else proof
        intrinsic.append({'id':f'{r["wires"]}:{r["seed"]}:{r["kind"]}','metrics':{m:metric(r['metrics'][m]['R29'],r['metrics'][m]['R30']) for m in ('t','cx','depth')},'optimal_t':cert.get('optimal_t'),'proof_status':cert.get('method','refused'),'extended_obstruction':ext,'rank_lower_bound':cert['rank_lower_bound'],'proved_lower_bound':cert['proved_lower_bound'],'R29_control_limitations':r['refused'],'R29_comparison_scope':'available R29 or earlier control evaluated on new R30 workload'})
    sym=[]
    for r in read('intrinsic_phase_rank_r30/symplectic.json.gz')['rows']:
        sym.append({'id':f'{r["wires"]}:{r["seed"]}:{r["kind"]}','R29_comparison_scope':'R29 controls evaluated on new R30 workload','metrics':{m:metric(r[m]['R29'],r[m]['R30']) for m in ('t','cx','depth')}})
    r29s=read('topological_modular_r29/summary.json');r30s=read('intrinsic_phase_rank_r30/summary.json');rating=read('intrinsic_phase_rank_r30/observable-rating-summary.json');read('intrinsic_phase_rank_r30/proof-witnesses.json.gz')
    if rating['rating_revision']!='R30' or rating['prior_rating']!=r29s['observable']['strict_score']:raise ValueError('rating provenance')
    suites={'general_full_unitary':general,'frozen_single_observable':single,'frozen_joint_observable':joint,'constrained_topology':topology,'frozen_phase_grammar':phase,'intrinsic_phase_rank':intrinsic,'intrinsic_symplectic_completed':sym}
    expected={'general_full_unitary':40,'frozen_single_observable':144,'frozen_joint_observable':24,'constrained_topology':12,'frozen_phase_grammar':24,'intrinsic_phase_rank':18,'intrinsic_symplectic_completed':7}
    for k,rows in suites.items():
        if len(rows)!=expected[k] or len({r['id'] for r in rows})!=len(rows):raise ValueError('panel cardinality/identity')
    if sum(r['optimal_t'] is not None for r in intrinsic)!=17:raise ValueError('proof status')
    aggregates={k:{m:sum(r['metrics'][m]['value'] for r in rows) for m in rows[0]['metrics']} for k,rows in suites.items()}
    return {'schema_version':1,'incumbent_revision':'R30','incumbent_implementation_commit':R30,'historical_revision':'R29','historical_commit':R29,'policy':'R30 portfolio is the incumbent. Keep best verified route per objective and inherit R29 records only where no better R30 route was measured. Do not select worse circuits solely because they are newer.','score':{'value':rating['strict_score'],'source_revision':'R30','status':'independently recompiled and replayed on unchanged frozen rubric','historical_R29':rating['prior_rating']},'suites':suites,'aggregates':aggregates,'other_tracks':{'noise':{'source_revision':'R29','status':'inherited modeled noise, not hardware','metrics':r29s['noise']},'intrinsic_checker':{'source_revision':'R30','status':'measured exact certificate checker','metrics':r30s['checker']},'intrinsic_linear':{'source_revision':'R30','status':'measured relative linear chart','metrics':r30s['linear']},'symplectic_uncompleted':r30s['symplectic']['uncompleted'],'hybrid_quantum_llm':{'status':'NOT_EVALUATED','note':'R30 and R29 have not been integrated into or trained/evaluated with the hybrid quantum LLM; a separate matched evaluation is required.'},'real_hardware_and_hosted_ci':{'status':'NOT_VERIFIED','note':'No new physical or hosted CI credit.'}},'acceptance_rule':{'correctness':'independently verify equivalent circuit, observable, layout and phase under the same grammar and inputs','performance':'compare per-case metrics and matched interfaces; retain incumbent on losses, report ties and genuine tradeoffs','noise':'use comparable profiles and report regressions; no noise or hardware claim from ideal counts','scope':'specialized proof and inherited scores remain distinct; no invented general superiority','frozen_receipts':'never rewrite historical R29/R30 evidence in place'},'source_sha256':dict(sorted(hashes.items()))}


def check_candidate(registry,suite,records):
    """Strict metric gate; numeric check does not itself establish correctness.
    Caller must independently replay the submitted receipt references.
    """
    expected={r['id']:r for r in registry['suites'][suite]};got={r['id']:r for r in records}
    if len(got)!=len(records) or set(expected)!=set(got):raise ValueError('candidate panel incomplete or duplicate')
    failures=[];wins=ties=0
    for k,old in expected.items():
        r=got[k]
        if r.get('verified') is not True or not isinstance(r.get('receipt'),str) or not r['receipt'].strip():raise ValueError('missing validation receipt')
        if set(r['metrics'])!=set(old['metrics']):raise ValueError('metric contract mismatch')
        for m,v in r['metrics'].items():
            if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError('invalid candidate metric')
            target=old['metrics'][m]['value']
            if v>target:failures.append({'id':k,'metric':m,'incumbent':target,'candidate':v})
            elif v<target:wins+=1
            else:ties+=1
    return {'numeric_gate_passed':not failures,'wins':wins,'ties':ties,'losses':failures,'note':'Independent correctness verification of referenced receipts is still required.'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--write',action='store_true');ap.add_argument('--check',action='store_true');ap.add_argument('--compare',type=Path);ap.add_argument('--suite');a=ap.parse_args();d=generate()
    if a.write:DEST.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    if a.check or a.compare:
        if json.loads(DEST.read_text())!=d:raise SystemExit('benchmark registry or source hashes differ')
    if a.compare:
        if a.suite not in d['suites']:raise SystemExit('specify --suite')
        verdict=check_candidate(d,a.suite,json.loads(a.compare.read_text()));print(json.dumps(verdict,indent=2));raise SystemExit(0 if verdict['numeric_gate_passed'] else 2)
    print(json.dumps({'incumbent':d['incumbent_revision'],'implementation_commit':d['incumbent_implementation_commit'],'score':d['score'],'suite_counts':{k:len(v) for k,v in d['suites'].items()},'aggregates':d['aggregates']},indent=2))
if __name__=='__main__':main()
