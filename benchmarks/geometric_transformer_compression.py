"""Train-only geometry calibration, validation rank selection and held-out gates."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer,CONTEXT,VOCAB
from axiom_gtc.geometric_transformer_compression import collect_covariances,allocate,apply_plan

ROOT=Path(__file__).resolve().parents[1]
INIT=ROOT/'benchmarks/hybrid-quantum-transformer-receipt.json'
SEED=261228;BATCH=16;CAL_BATCHES=16;UPDATES=300;LR=.0015;TARGETS=(.20,.25,.30);GATE=.005
spec=importlib.util.spec_from_file_location('frozen_transformer_benchmark',ROOT/'benchmarks/hybrid_quantum_transformer.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def original_spec(mode):
    r=json.loads(INIT.read_text());selected='wall_matched' if mode=='classical' else 'matched';cp=r['arms'][mode][selected]['checkpoint'];p=ROOT/cp['path']
    if sha(p)!=cp['sha256']:raise ValueError('original checkpoint digest')
    return {'path':cp['path'],'sha256':cp['sha256'],'bytes':cp['bytes'],'selection':selected,'plan':None}


def load_model(mode,cp):
    model=HybridQuantumTransformer(mode)
    if cp['plan'] is not None:model=apply_plan(model,cp['plan'],initialize=False)
    path=ROOT/cp['path'] if not Path(cp['path']).is_absolute() else Path(cp['path'])
    if sha(path)!=cp['sha256']:raise ValueError('checkpoint digest')
    with np.load(path,allow_pickle=False) as data:model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return model


def save_model(model,state,plan,dest):
    dest.parent.mkdir(parents=True,exist_ok=True);model.load_state_dict(state)
    if dest.exists():raise ValueError('refuse overwrite of checkpoint')
    np.savez_compressed(dest,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    return {'path':str(dest.relative_to(ROOT)) if dest.is_relative_to(ROOT) else str(dest),'sha256':sha(dest),'bytes':dest.stat().st_size,'plan':plan}


def train_batches(train,seed,count):
    rng=np.random.default_rng(seed);out=[];h=hashlib.sha256()
    for _ in range(count):
        start=rng.integers(0,len(train)-CONTEXT,size=BATCH);h.update(start.astype('<i8',copy=False).tobytes());out.append(torch.from_numpy(train[start[:,None]+np.arange(CONTEXT+1)[None,:]]))
    return out,h.hexdigest()


def tune(model,train_batches,val):
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01);best=None;bestval=float('inf');history=[];ts=vs=0.
    def validate(step):
        nonlocal best,bestval,vs
        start=time.perf_counter();v=b.evaluate(model,val);vs+=time.perf_counter()-start
        if v['nll']<bestval:bestval=v['nll'];best={'step':step,'validation':v,'state':{k:x.detach().clone() for k,x in model.state_dict().items()}}
        history.append({'step':step,'validation':v})
    validate(0)
    for i,batch in enumerate(train_batches,1):
        t=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);logits=model(batch[:,:-1]);loss=F.cross_entropy(logits.reshape(-1,VOCAB),batch[:,1:].reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();ts+=time.perf_counter()-t
        if i%100==0 or i==len(train_batches):validate(i)
    return {'best':best,'training_seconds':ts,'validation_seconds':vs,'history':history}


def run_mode(mode,destination):
    parts,meta=b.data();train,val,_=parts;cp=original_spec(mode);original=load_model(mode,cp);ov=b.evaluate(original,val);base_params=sum(p.numel() for p in original.parameters());cal,hc=train_batches(train,SEED+1,CAL_BATCHES);batches,ht=train_batches(train,SEED+2,UPDATES)
    start=time.perf_counter();covs,counts=collect_covariances(original,[x[:,:-1] for x in cal]);cal_s=time.perf_counter()-start
    dense=copy.deepcopy(original);t=tune(dense,batches,val);best=t.pop('best');densecp=save_model(dense,best['state'],None,destination/f'{mode}-dense-continued.npz');dense_info={'validation':best['validation'],'selected_update':best['step'],'checkpoint':densecp,**t};print(mode,'dense continued',best['validation']['nll'],flush=True)
    out={}
    for method in ('svd','geometry'):
        candidates=[];trained=[]
        for target in TARGETS:
            plan=allocate(original,method,target,covs);candidate=apply_plan(copy.deepcopy(original),plan,covs);t=tune(candidate,batches,val);best=t.pop('best');p=sum(a.numel() for a in candidate.parameters());s=1-p/base_params;ok=s>=.2 and best['validation']['nll']<=ov['nll']+GATE
            item={'plan':plan,'parameters':p,'savings':s,'selected_update':best['step'],'validation':best['validation'],'validation_delta_from_frozen':best['validation']['nll']-ov['nll'],'validation_gate':bool(ok),**t};candidates.append(item);trained.append((candidate,best['state']))
            print(mode,method,target,'best val',best['validation']['nll'],'params',p,'gate',ok,flush=True)
        passers=[i for i,x in enumerate(candidates) if x['validation_gate']]
        if passers:chosen=min(passers,key=lambda i:(candidates[i]['parameters'],candidates[i]['validation']['nll']))
        else:chosen=min(range(len(candidates)),key=lambda i:(candidates[i]['validation']['nll'],candidates[i]['parameters']))
        item=candidates[chosen];model,state=trained[chosen];save=save_model(model,state,item['plan'],destination/f'{mode}-{method}-selected.npz');out[method]={'candidates':candidates,'selected_index':chosen,'selected_checkpoint':save,'selection':'fewest parameters passing validation gate, then validation NLL; if none, lowest validation NLL (not admitted)'}
    return {'mode':mode,'original_checkpoint':cp,'original_validation':ov,'original_parameters':base_params,'calibration_train_window_sha256':hc,'calibration_tokens_per_linear':counts,'calibration_seconds':cal_s,'fine_tune_batch_start_sha256':ht,'fine_tune_updates_per_candidate':UPDATES,'dense_continued':dense_info,'methods':out}


def evaluate_checkpoint(mode,cp):
    parts,_=b.data();model=load_model(mode,cp);test=b.evaluate(model,parts[-1]);valid=b.evaluate(model,parts[1]);lat,trials=b.inference_time(model,parts[-1]);return {'test':test,'validation':valid,'parameter_count':sum(p.numel() for p in model.parameters()),'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'checkpoint_file_bytes':cp['bytes'],'inference_seconds':lat,'inference_trials_seconds':trials,'whole_process_peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def evaluate_isolated(mode,cp):
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--evaluate',mode,'--checkpoint-json',json.dumps(cp)],cwd=ROOT,text=True,capture_output=True,check=True)
    return json.loads(p.stdout)


def run(destination):
    results={};parts,meta=b.data()
    for mode in ('classical','hybrid'):
        r=run_mode(mode,destination);orig=evaluate_isolated(mode,r['original_checkpoint']);dense=evaluate_isolated(mode,r['dense_continued']['checkpoint']);r['original_evaluation']=orig;r['dense_continued']['evaluation']=dense
        for name,o in r['methods'].items():
            selected=o['candidates'][o['selected_index']];v=evaluate_isolated(mode,o['selected_checkpoint']);delta=v['test']['nll']-orig['test']['nll'];dd=v['test']['nll']-dense['test']['nll'];s=1-v['parameter_count']/orig['parameter_count'];o['evaluation']=v;o['admission']={'savings':s,'heldout_delta_from_frozen':delta,'heldout_delta_from_equal_update_dense':dd,'validation_gate':selected['validation_gate'],'frozen_quality_gate':bool(selected['validation_gate'] and s>=.2 and delta<=GATE),'strict_equal_finetune_gate':bool(selected['validation_gate'] and s>=.2 and delta<=GATE and dd<=GATE and selected['validation']['nll']-r['dense_continued']['validation']['nll']<=GATE),'latency_ratio_original_over_candidate':orig['inference_seconds']/v['inference_seconds']}
            print(mode,name,'selected test',v['test'],'admission',o['admission'],flush=True)
        results[mode]=r
    files=['src/axiom_gtc/geometric_transformer_compression.py','src/axiom_gtc/hybrid_quantum_transformer.py','benchmarks/geometric_transformer_compression.py','benchmarks/hybrid_quantum_transformer.py','benchmarks/hybrid-quantum-transformer-receipt.json','benchmarks/data/qtoken_alice_normalized.txt.gz']
    return {'source_GTC_commit':'9adc9a77b28cece1ff37be8bcd34ead111ed1b1c','source_sha256':{p:sha(ROOT/p) for p in files},'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'platform':platform.platform(),'seed':SEED,'data':meta,'rank_target_savings':list(TARGETS),'calibration_batches':CAL_BATCHES,'fine_tune_updates':UPDATES,'learning_rate':LR,'gate_max_NLL_delta':GATE,'methods':{'svd':'strong fused-QKV plus individual attention/FFN linear unweighted SVD, normalized singular-tail global rank budget','geometry':'train-only augmented covariance metric, direct per-head affine QK score-kernel factorization with original scale and V head width, weighted value/output/FFN SVD; same global rank budget'},'results':results,'scope':'Same actual frozen trained checkpoints and pinned data. Train-only calibration/fine-tuning, validation-only plan and checkpoint selection, test only original/dense-control and selected per-method checkpoints. CPU matched full test-block forward repeats, isolated whole-process peak RSS includes PyTorch runtime. No generic superiority, no hardware claim.'}

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--checkpoint-dir',type=Path);p.add_argument('--evaluate',choices=('classical','hybrid'));p.add_argument('--checkpoint-json');a=p.parse_args()
    if a.evaluate:print(json.dumps(evaluate_checkpoint(a.evaluate,json.loads(a.checkpoint_json))))
    elif a.out and a.checkpoint_dir:a.out.write_text(json.dumps(run(a.checkpoint_dir.resolve()),indent=2)+'\n')
    else:p.error('out and checkpoint-dir or evaluate and checkpoint-json required')
