"""Frozen independent bounded external split decoder repeat, both codes and axes."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pymatching
from scipy.stats import fisher_exact
from axiom_gtc.independent_stim_memory import export_stim_memory, split_projection
from benchmark_correlated_detector_r18 import setup_arm
from benchmark_independent_qec import tesseract_predict, hash_array, outcome
from benchmark_tesseract_reference import interval


def run_one(manifest, directory, ri, ai, xi):
    arm, axis = manifest['arms'][ai], manifest['axes'][xi]
    p, n = manifest['panel'][ri]['p'], manifest['panel'][ri]['shots_per_axis_per_arm']
    rounds = manifest['rounds']
    seed = 341000 + 100*ri + 10*ai + xi
    s, _ = setup_arm(arm, manifest['schedule_seed'])
    profile = {k:p for k in ('cnot','prep','readout','idle')}
    profile['correlated_idle'] = 0.
    joint = export_stim_memory(s, axis, rounds, profile)
    split = export_stim_memory(s, axis, rounds, profile, joint=False)
    cols = split_projection(joint,split)
    jdem = joint.circuit.detector_error_model()
    dem = split.circuit.detector_error_model()
    d, truth = joint.circuit.compile_detector_sampler(seed=seed).sample(n,separate_observables=True)
    ds = d[:,cols]
    pred, setup, elapsed = tesseract_predict(dem,ds,'bounded')
    assert pred.shape == truth.shape
    result = outcome(pred,truth,n,elapsed)
    result['setup_seconds'] = setup
    # No-noise sanity control with frozen circuit/schedule/axis.
    quiet = export_stim_memory(s,axis,rounds,{k:0. for k in profile})
    qd,qt = quiet.circuit.compile_detector_sampler(seed=seed+2000).sample(16,separate_observables=True)
    assert not np.any(qd) and not np.any(qt)
    try:
        graph = split.circuit.detector_error_model(decompose_errors=True)
        matching = pymatching.Matching.from_detector_error_model(graph)
        other = matching.decode_batch(ds)
        control = outcome(other,truth,n,0.)
    except (ValueError,RuntimeError) as exc:
        control = {'status':'refused','reason':str(exc)[:400]}
    name = f'{ri}-{ai}-{xi}'
    pack = lambda x: np.packbits(x,axis=1,bitorder='little')
    np.savez_compressed(directory/f'{name}.npz',detectors=pack(d),truth=pack(truth),prediction=pack(pred),
                        split_columns=np.asarray(cols,dtype=np.int32),detector_count=jdem.num_detectors,logical_count=dem.num_observables)
    row = {'arm':arm,'axis':axis,'p':p,'seed':seed,'rounds':rounds,'shots':n,'data_qubits':s.n,'logical_qubits':s.code.k,'total_wires':s.max_wire,
           'profile':profile,'joint_detectors':jdem.num_detectors,'split_detectors':dem.num_detectors,'result':result,'strict_pymatching':control,
           'detector_sha256':hash_array(d),'truth_sha256':hash_array(truth),'sample_file':f'{name}.npz',
           'sample_sha256':hashlib.sha256((directory/f'{name}.npz').read_bytes()).hexdigest(),
           'joint_circuit_sha256':hashlib.sha256(str(joint.circuit).encode()).hexdigest(),
           'split_dem_sha256':hashlib.sha256(str(dem).encode()).hexdigest(),
           'versions':{k:importlib.metadata.version(k) for k in ('stim','tesseract-decoder','pymatching','numpy','scipy')},'no_noise_shots':16}
    (directory/f'{name}.json').write_text(json.dumps(row,indent=2)+'\n')
    print(name,arm,axis,p,result,flush=True)


def summarize(manifest,directory):
    rows=[json.loads(path.read_text()) for path in sorted(directory.glob('[0-9]-[0-9]-[0-9].json'))]
    panel=[]
    seen=set()
    prior_matches=0
    for r in rows:
        key=(r['p'],r['arm'],r['axis']); assert key not in seen; seen.add(key)
        ri=next(i for i,opts in enumerate(manifest['panel']) if opts['p']==r['p'])
        ai=manifest['arms'].index(r['arm']); xi=manifest['axes'].index(r['axis'])
        assert r['seed']==341000+100*ri+10*ai+xi
        assert r['shots']==manifest['panel'][ri]['shots_per_axis_per_arm']
        assert r['rounds']==manifest['rounds'] and r['sample_file']==f'{ri}-{ai}-{xi}.npz'
        if r['p'] in (.002,.005):
            previous=directory.parent/'independent-qec-check'/f'main-{("cross2","bb72")[ai]}-{r["p"]}.json'
            if previous.exists():
                prior_row=next(old for old in json.loads(previous.read_text())['rows'] if old['axis']==r['axis'])
                assert prior_row['stim_circuit_sha256']==r['joint_circuit_sha256']
                prior_matches+=1
        raw=directory/r['sample_file']; assert hashlib.sha256(raw.read_bytes()).hexdigest()==r['sample_sha256']
        x=np.load(raw,allow_pickle=False)
        assert len(x['truth'])==r['shots']
        assert hashlib.sha256(x['detectors'].tobytes()).hexdigest()==r['detector_sha256']
        assert hashlib.sha256(x['truth'].tobytes()).hexdigest()==r['truth_sha256']
        assert hashlib.sha256(x['prediction'].tobytes()).hexdigest()==r['result']['prediction_sha256']
        assert int(np.any(x['truth']!=x['prediction'],axis=1).sum())==r['result']['failures']
    for opts in manifest['panel']:
        p=opts['p']; outcomes=[]
        for arm in manifest['arms']:
            matched=[r for r in rows if r['p']==p and r['arm']==arm]
            if {r['axis'] for r in matched}!=set(manifest['axes']):break
            f=sum(r['result']['failures'] for r in matched); n=sum(r['shots'] for r in matched)
            outcomes.append({'arm':arm,'failures':f,'shots':n,'rate':f/n,'wilson_95':interval(f,n),'decoding_seconds':sum(r['result']['decode_seconds'] for r in matched)})
        if len(outcomes)!=2:continue
        table=[[r['failures'],r['shots']-r['failures']] for r in outcomes]
        panel.append({'p':p,'arms':outcomes,'fisher_exact_two_sided':float(fisher_exact(table).pvalue)})
    ordered=sorted(panel,key=lambda r:r['fisher_exact_two_sided']); prev=0.
    for i,r in enumerate(ordered):
        prev=max(prev,min(1.,(len(manifest['panel'])-i)*r['fisher_exact_two_sided']));r['holm_adjusted_p']=prev
    (directory/'summary.json').write_text(json.dumps({'complete_rows':len(rows),'expected_rows':len(manifest['panel'])*len(manifest['arms'])*len(manifest['axes']),'prior_circuit_hash_matches':prior_matches,'panel':panel},indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dir',required=True,type=Path);parser.add_argument('--cell',nargs=3,type=int);parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
    manifest=json.loads((args.dir/'preregistered.json').read_text())
    if args.summarize:summarize(manifest,args.dir)
    else:run_one(manifest,args.dir,*args.cell)
