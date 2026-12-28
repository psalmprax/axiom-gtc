"""Canonical R31 incumbent assembled from immutable measured receipts.

The incumbent is per workload and per objective, not an assertion that one
circuit minimizes every metric. Inherited R29 records remain explicitly
labeled; the frozen observable score is not a new R30 evaluation.
"""
from pathlib import Path
import argparse,gzip,hashlib,json,math
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'benchmarks';DEST=B/'CURRENT_COMPILER_BENCHMARK.json'
R29='6e2944869aa9b8500101250e3558d963b82c12de';R30='297dd5df8c47f64ce8800eaef71074ab50116791';R31='a3a346547c58dd43e2f63ba2e2b221e616402a8d'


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
    rated31=read('open_symplectic_r31/validation.json.gz')['cases'];rating31=read('open_symplectic_r31/summary.json');cap31=read('open_symplectic_r31/cap.json.gz');fresh31=read('open_symplectic_r31/fresh.json.gz')
    if rating31['rating_revision']!='R31' or rating31['prior_rating']!=rating['strict_score'] or len(rated31)!=24:raise ValueError('R31 rating provenance')
    def advance(record,new):
        old=record['value']
        if new>old or not isinstance(new,(int,float)) or not math.isfinite(new):raise ValueError('R31 incumbent regression')
        return {**record,'value':new,'source_revision':'R31' if new<old else record['source_revision'],'historical_R30':old}
    for i,(r,z) in enumerate(zip(rated31,rated)):
        if r['case_index']!=i or r['family']!=z['family']:raise ValueError('R31 observable identity mismatch')
        for j,s in enumerate(r['single']):
            row=single[i*6+j];row['R31_replayed']=True
            for m,k in [('cx','cx'),('depth','max_depth')]:
                if not s[m]['chosen']['verified']:raise ValueError('unverified R31 route')
                row['metrics'][m]=advance(row['metrics'][m],s[m]['chosen'][k])
        row=joint[i];row['R31_replayed']=True
        for m,k in [('cx','cx'),('depth','max_depth')]:
            if r['joint'][m]['settings_budget']!=row['settings_budget']:raise ValueError('R31 measurement settings')
            row['metrics'][m]=advance(row['metrics'][m],r['joint'][m]['exact_R31'][k])
    if len(cap31['cases'])!=7 or sum(q['admitted'] and q['reference_contained'] for q in cap31['cases'])!=1 or len(fresh31['cases'])!=12:raise ValueError('R31 control cardinality')
    transfer=read('open_symplectic_r31/model-transfer.json.gz')['rows']
    if len(transfer)!=4 or {r['mode'] for r in transfer}!={'phase','wide-phase'} or any(r['full_argmax_differences'] or r['full_logit_max_error']>=1e-9 or r['shared_angle_vjp_max_error']>=1e-10 for r in transfer):raise ValueError('R31 model transfer receipts')
    transfer_metrics={r['mode']:{'conventional_native_cx':r['portfolio']['baseline_best'][0],'r31_min_cx':r['portfolio']['r31_cx_best'][0],'r31_balanced_cx':r['portfolio']['r31_balanced'][0],'balanced_max_depth':r['portfolio']['r31_balanced'][1]} for r in transfer}
    r32=read('factored_phase_r32/actual-model.json.gz')['rows'];wide32=read('factored_phase_r32/wide-model.json.gz')['rows'];graph32=read('factored_phase_r32/graph-manifest.json')['rows'];widegraph32=read('factored_phase_r32/wide-graph-manifest.json')['rows'];training32=read('factored_phase_r32/head-training.json.gz')['rows'];classical32=read('factored_phase_r32/matched-classical.json.gz')['rows']
    if len(r32)!=4 or len(wide32)!=2 or len(training32)!=4 or len(classical32)!=2 or sum(r['targets'] for r in r32)!=81296:raise ValueError('R32 evidence completeness')
    if any(any(c['argmax_differences'] or c['logit_error']>=1e-9 for c in r['checks'].values()) or r['factor_speedup']['selected_full_model']<1.03 for r in r32):raise ValueError('R32 inference admission')
    if [v['width'] for v in widegraph32]!=[64,128,256,512,1024,2048,4096] or any(v['local_features_exact']!=22 for v in widegraph32):raise ValueError('R32 structured family')
    search32=read('factored_phase_r32/search-kernel.json.gz');searchad32=read('factored_phase_r32/search-admission.json.gz')['rows'];assert search32['candidate_arithmetic']==83 and len(searchad32)==2
    exec32={'revision':'R32','status':'OPT_IN_VALIDATED_CPU_EXECUTION','scope':'actual four R6 checkpoints; unchanged model weights, fused and factored routes; not general compiler rating or hardware advantage','predictions_preserved':sum(r['targets'] for r in r32),'selected_routes':[{'mode':r['mode'],'folder':r['folder'],'route':r['validation_selected'],'heldout_speedup':r['factor_speedup']['selected_full_model'],'factor_simd_vjp_speedup':r['factor_speedup']['simd_vjp']} for r in r32],'arithmetic_graphs':{v['name']:v['total_arithmetic'] for v in graph32},'structured_widths':[{k:v[k] for k in ('width','arithmetic','independent_angles','readouts','local_features_exact','global_power')} for v in widegraph32],'head_training_speedups':[r['speedup'] for r in training32],'matched_classical':'same fused trunk, fresh and warm controls; no consistent hybrid quality/speed superiority','searched_kernel':{'arithmetic':83,'kernel_speedups':[r['speedup'] for r in search32['rows']],'whole_model':'optional; no robust whole-model promotion','test_speedups':[r['test_speedup'] for r in searchad32]}}
    r33static=read('coherent_residual_r33/static.json.gz')['rows'];r33adaptive=read('coherent_residual_r33/adaptive.json.gz')['rows'];r33coherence=read('coherent_residual_r33/coherence.json.gz')['rows'];r33warm=read('coherent_residual_r33/warm.json.gz')['rows'];r33replay=read('coherent_residual_r33/checkpoint-replay.json.gz')['rows'];r33index=read('coherent_residual_r33/compact-index.json.gz');r33span=read('coherent_residual_r33/feature-span.json.gz')['rows'];r33memory=read('coherent_residual_r33/memory.json.gz');r33ensemble=read('coherent_residual_r33/compact-ensemble.json.gz')['rows']
    if len(r33replay)!=34 or any(r['test_nll_error']>=1e-10 or not r['accuracy_match'] for r in r33replay):raise ValueError('R33 checkpoint replay')
    if len(r33ensemble)!=2 or any(r['nll_error']>=1e-10 or r['actual']['targets']!=20324 for r in r33ensemble):raise ValueError('R33 compact inference replay')
    if any(v['exact_count_mismatches'] or v['all_observed_training_context_rows']!=465661 for v in r33index['all_training_rows']):raise ValueError('R33 exact index replay')
    m33=next(v for v in r33memory['selected_memory'] if v['mode']=='all')
    comparisons=[]
    for panel in r33memory['rows']:
        vals=panel['results'];cp=next(v for v in vals if v['memory_id']==m33['id'] and v['experts']==['classical1','classical2']);hp=next(v for v in vals if v['memory_id']==m33['id'] and v['experts']==['entangled','classical1'])
        comparisons.append({'folder':panel['folder'],'hybrid_pair_ppl':hp['adaptive_test']['perplexity'],'classical_pair_ppl':cp['adaptive_test']['perplexity']})
    learn33={'revision':'R33','scope':'full-model warm learning, exact character feature-span audit and train-only predictive memory; original regression corpus not blind','checkpoint_replays':len(r33replay),'trained_update_count':800,'independent_new_formal_features':[r['independent_new_directions_lower_bound'] for r in r33span],'original_memory_bytes':r33index['original_table_bytes'],'exact_index_options':[{k:v[k] for k in ('index','bytes','reduction','lookup_speedup')} for v in r33index['candidates']],'exact_training_context_rows':465661,'hybrid_pair_replay':[r['actual'] for r in r33ensemble],'matched_classical_pair_comparison':comparisons,'status':'exact compressed memory validated; no consistent quantum predictive superiority'}
    aggregates={k:{m:sum(r['metrics'][m]['value'] for r in rows) for m in rows[0]['metrics']} for k,rows in suites.items()}
    return {'schema_version':1,'incumbent_revision':'R31','incumbent_implementation_commit':R31,'previous_incumbent_revision':'R30','previous_incumbent_commit':R30,'historical_revision':'R29','historical_commit':R29,'policy':'R31 observable portfolio is the incumbent. Preserve R30 specialist and full-unitary results and R29 records where not improved. Keep best verified routes per objective. Do not select worse circuits solely because they are newer.','score':{'value':rating31['strict_score'],'source_revision':'R31','status':'independently checked open chart and bounded contraction on unchanged frozen rubric','historical_R30':rating['strict_score'],'historical_R29':rating['prior_rating']},'suites':suites,'aggregates':aggregates,'other_tracks':{'R31_sliced_cap':{'source_revision':'R31','status':'one additional hard query admitted under logical coefficient cap; six refuse','admitted':rating31['hard_cap_admitted'],'tested':36},'R31_fresh':{'source_revision':'R31','status':'separate restricted R30 controller comparison; no rubric credit','cases':12,'wins':sum(q['verdict']['cx']['outcome']=='win' for q in fresh31['cases'])},'noise':{'source_revision':'R29','status':'inherited modeled noise, not hardware','metrics':r29s['noise']},'intrinsic_checker':{'source_revision':'R30','status':'measured exact certificate checker','metrics':r30s['checker']},'intrinsic_linear':{'source_revision':'R30','status':'measured relative linear chart','metrics':r30s['linear']},'symplectic_uncompleted':r30s['symplectic']['uncompleted'],'hybrid_quantum_llm':{'status':'R32_CPU_EXECUTION_VALIDATED','note':'R31 ideal circuit transfer checked on four actual R6 trained checkpoints; R32 provides separately measured CPU acceleration with validation-selected opt-in routes. No physical superiority or new trained language quality claim.','r32_execution':exec32,'r33_learning_memory':learn33,'preserved_test_predictions':sum(r['targets'] for r in transfer),'max_logit_error':max(r['full_logit_max_error'] for r in transfer),'native_circuit_metrics':transfer_metrics},'real_hardware_and_hosted_ci':{'status':'NOT_VERIFIED','note':'No new physical or hosted CI credit.'}},'acceptance_rule':{'correctness':'independently verify equivalent circuit, observable, layout and phase under the same grammar and inputs','performance':'compare per-case metrics and matched interfaces; retain incumbent on losses, report ties and genuine tradeoffs','noise':'use comparable profiles and report regressions; no noise or hardware claim from ideal counts','scope':'specialized proof and inherited scores remain distinct; no invented general superiority','frozen_receipts':'never rewrite historical R29/R30/R31 evidence in place'},'source_sha256':dict(sorted(hashes.items()))}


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
