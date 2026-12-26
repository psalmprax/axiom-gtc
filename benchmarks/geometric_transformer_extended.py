"""Validation-triggered classical 20% compression extension; original receipt untouched."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('geometric_compress_benchmark',ROOT/'benchmarks/geometric_transformer_compression.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
EXTENDED_UPDATES=900


def run(destination):
    p=ROOT/'benchmarks/geometric-transformer-compression-receipt.json';initial=json.loads(p.read_text());r=initial['results']['classical'];parts,_=b.b.data();train,val,_=parts
    # This extension rule is triggered exclusively by BOTH algorithms missing
    # the original frozen validation gate at 20% target after 300 updates.
    candidates={k:v['candidates'][0] for k,v in r['methods'].items()}
    if any(v['plan']['requested_savings']!=.2 or v['validation_gate'] for v in candidates.values()):raise ValueError('extension trigger does not apply')
    original=b.load_model('classical',r['original_checkpoint']);cal,hc=b.train_batches(train,b.SEED+1,b.CAL_BATCHES);batches,ht=b.train_batches(train,b.SEED+2,EXTENDED_UPDATES);covs,counts=b.collect_covariances(original,[x[:,:-1] for x in cal]);assert hc==r['calibration_train_window_sha256']
    out={};orig=r['original_evaluation']
    for method in ('dense','svd','geometry'):
        plan=None if method=='dense' else candidates[method]['plan'];model=copy.deepcopy(original)
        if plan is not None:model=b.apply_plan(model,plan,covs)
        t=b.tune(model,batches,val);best=t.pop('best');cp=b.save_model(model,best['state'],plan,destination/f'classical-{method}-extended900.npz');ev=b.evaluate_isolated('classical',cp)
        out[method]={'checkpoint':cp,'validation':best['validation'],'selected_update':best['step'],'evaluation':ev,**t};print(method,best['validation']['nll'],ev['test'],flush=True)
    for k in ('svd','geometry'):
        a=out[k];s=1-a['evaluation']['parameter_count']/orig['parameter_count'];vd=a['validation']['nll']-r['original_validation']['nll'];td=a['evaluation']['test']['nll']-orig['test']['nll'];dd=a['evaluation']['test']['nll']-out['dense']['evaluation']['test']['nll'];dv=a['validation']['nll']-out['dense']['validation']['nll']
        a['admission']={'savings':s,'validation_delta_from_frozen':vd,'heldout_delta_from_frozen':td,'heldout_delta_from_equal_update_dense':dd,'frozen_quality_gate':bool(s>=.2 and vd<=b.GATE and td<=b.GATE),'strict_equal_finetune_gate':bool(s>=.2 and vd<=b.GATE and td<=b.GATE and dd<=b.GATE and dv<=b.GATE)}
    return {'initial_receipt_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('benchmarks/geometric_transformer_extended.py','benchmarks/geometric_transformer_compression.py','src/axiom_gtc/geometric_transformer_compression.py')},'trigger':'both 20% classical validation candidates failed +.005 gate at 300 updates; extension to 900 declared before test outcomes used; same initial frozen ranks, no reranking or test tuning','updates':EXTENDED_UPDATES,'calibration_train_window_sha256':hc,'calibration_tokens_per_linear':counts,'fine_tune_batch_start_sha256':ht,'results':out,'scope':'Same pinned classical checkpoint, same fixed 20% plans, train-only 900 updates restarted from original, validation checkpoint selection, dense control same updates; independent heldout evaluation.'}

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint-dir',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(a.checkpoint_dir.resolve()),indent=2)+'\n')
