"""Held-out causal character Transformer pilot with matched classical budget."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
import math
import numpy as np
import torch
from torch.nn import functional as F
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer,TorchQuantumFeatures,CONTEXT,VOCAB,MODEL_DIM,HEADS
from axiom_gtc.quantum_next_token import QuantumFeatures,mps_state_reference
from axiom_gtc.quantum_feature_adjoint import AdjointQuantumFeatures

ROOT=Path(__file__).resolve().parents[1]
CORPUS=ROOT/'benchmarks/data/qtoken_alice_normalized.txt.gz'
TEXT_SHA='d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0'
GZIP_SHA='ab11b95e6c0150df76bad018f6f6593c6f361a2b0a72f04778403d2c7d736eed'
ALPHABET=' abcdefghijklmnopqrstuvwxyz';SEED=261226;BATCH=16;UPDATES=600;MAX_CLASSICAL_UPDATES=6000
LR=.003


def data():
    blob=CORPUS.read_bytes();text=gzip.decompress(blob)
    if hashlib.sha256(blob).hexdigest()!=GZIP_SHA or hashlib.sha256(text).hexdigest()!=TEXT_SHA:raise ValueError('pinned corpus hash mismatch')
    ids=np.array([ALPHABET.index(c) for c in text.decode('ascii')],dtype=np.int64)
    bounds=(0,len(ids)*7//10,len(ids)*85//100,len(ids));parts=[ids[a:b] for a,b in zip(bounds,bounds[1:])]
    return parts,{'alphabet':ALPHABET,'source':'same pinned corpus as qtoken-alice-receipt.json','normalized_sha256':TEXT_SHA,'gzip_sha256':GZIP_SHA,'normalized_chars':len(ids),'boundaries':list(bounds),'partition_targets':[len(p)-1 for p in parts],'context':CONTEXT,'evaluation_scope':'nonoverlapping 24-token causal blocks, all within-partition next-token targets except initial token; partial last block loss-masked, no cross-partition windows'}


def blocks(part):
    n=len(part)-1;count=(n+CONTEXT-1)//CONTEXT;x=np.zeros((count,CONTEXT),np.int64);y=x.copy();mask=np.zeros((count,CONTEXT),bool)
    for i in range(count):
        start=i*CONTEXT;m=min(CONTEXT,n-start);x[i,:m]=part[start:start+m];y[i,:m]=part[start+1:start+m+1];mask[i,:m]=True
    return x,y,mask


def metrics(nll,correct,count):
    nll=float(nll/count);return {'nll':nll,'perplexity':math.exp(nll),'accuracy':float(correct/count),'targets':int(count)}


@torch.no_grad()
def evaluate(model,part):
    model.eval();x,y,mask=blocks(part);loss=correct=count=0
    for i in range(0,len(x),BATCH):
        t=torch.from_numpy(x[i:i+BATCH]);target=torch.from_numpy(y[i:i+BATCH]);valid=torch.from_numpy(mask[i:i+BATCH]);logits=model(t)
        nll=F.cross_entropy(logits.reshape(-1,VOCAB),target.reshape(-1),reduction='none').reshape(valid.shape)
        loss+=float(nll[valid].double().sum());correct+=int(((logits.argmax(-1)==target)&valid).sum());count+=int(valid.sum())
    return metrics(loss,correct,count)


@torch.no_grad()
def inference_time(model,part):
    model.eval();x,_,_=blocks(part);t=torch.from_numpy(x);trials=[]
    for _ in range(5):
        start=time.perf_counter()
        for i in range(0,len(t),BATCH):model(t[i:i+BATCH])
        trials.append(time.perf_counter()-start)
    return statistics.median(trials),trials


def snapshot(model):return {k:v.detach().clone() for k,v in model.state_dict().items()}


def checkpoint(model,state,path):
    model.load_state_dict(state);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    return {'path':str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}


def fit(mode,parts,checkpoint_dir,seed,budget=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed+1);train,val,test=parts
    model=HybridQuantumTransformer(mode);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    history=[];best=None;bestval=float('inf');train_s=0.;val_s=0.;fit_start=time.perf_counter();matched=None;starts_hash=hashlib.sha256();first_loss=None;last_loss=None
    def validation(step):
        nonlocal val_s,best,bestval
        start=time.perf_counter();v=evaluate(model,val);val_s+=time.perf_counter()-start
        if v['nll']<bestval:bestval=v['nll'];best={'step':step,'validation':v,'state':snapshot(model)}
        history.append({'step':step,'validation_nll':v['nll'],'training_seconds':train_s})
    step=0
    while True:
        start=time.perf_counter();model.train();indices=rng.integers(0,len(train)-CONTEXT,size=BATCH);windows=indices[:,None]+np.arange(CONTEXT+1)[None,:];batch=torch.from_numpy(train[windows]);x=batch[:,:-1];y=batch[:,1:]
        if step<UPDATES:starts_hash.update(indices.astype('<i8',copy=False).tobytes())
        opt.zero_grad(set_to_none=True);logits=model(x);loss=F.cross_entropy(logits.reshape(-1,VOCAB),y.reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        last_loss=float(loss.detach());train_s+=time.perf_counter()-start;step+=1
        if first_loss is None:first_loss=last_loss
        if step%100==0 or step==UPDATES:validation(step)
        if step==UPDATES:matched={'best':best.copy(),'training_seconds':train_s,'validation_seconds':val_s,'total_fit_seconds':time.perf_counter()-fit_start,'history_count':len(history),'training_examples':step*BATCH*CONTEXT}
        if mode=='hybrid' and step>=UPDATES:break
        if mode=='classical' and step>=UPDATES and (train_s>=budget or step>=MAX_CLASSICAL_UPDATES):
            if history[-1]['step']!=step:validation(step)
            break
    extended={'best':best.copy(),'training_seconds':train_s,'validation_seconds':val_s,'total_fit_seconds':time.perf_counter()-fit_start,'history_count':len(history),'training_examples':step*BATCH*CONTEXT,'updates':step}
    def result(run,name):
        selected=run['best'];cp=checkpoint(model,selected['state'],checkpoint_dir/f'{name}-seed{seed}.npz');v=evaluate(model,val);t=evaluate(model,test);s,times=inference_time(model,test)
        return {'selected_update':selected['step'],'validation':v,'test':t,'training_seconds':run['training_seconds'],'validation_seconds':run['validation_seconds'],'total_fit_seconds':run['total_fit_seconds'],'training_examples':run['training_examples'],'test_inference_seconds':s,'test_inference_trials_seconds':times,'checkpoint':cp}
    metrics_matched=result(matched,mode+'-matched');out={'mode':mode,'seed':seed,'matched_updates':UPDATES,'parameter_count':sum(p.numel() for p in model.parameters()),'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'first_training_loss':first_loss,'last_training_loss':last_loss,'matched_batch_start_sha256':starts_hash.hexdigest(),'matched':metrics_matched,'validation_history':history,'total_updates':step}
    if mode=='classical':out['wall_matched']=result(extended,'classical-wall');out['wall_target_training_seconds']=budget;out['wall_target_reached']=train_s>=budget
    if mode=='hybrid':out['trained_angles']=model.block2.ffn.circuit.theta.detach().tolist()
    return out


def ngram(parts):
    train,val,test=parts;start=time.perf_counter()
    uni=np.bincount(train,minlength=VOCAB).astype(float);bi=np.bincount(train[:-1]*VOCAB+train[1:],minlength=VOCAB**2).reshape(VOCAB,VOCAB).astype(float)
    tri=np.bincount((train[:-2]*VOCAB+train[1:-1])*VOCAB+train[2:],minlength=VOCAB**3).reshape(VOCAB,VOCAB,VOCAB).astype(float)
    u=(uni+1)/(uni.sum()+VOCAB)
    def predict(part,beta,alpha):
        x,y,m=blocks(part);counts=bi[x];back=(counts+beta*u)/(counts.sum(-1,keepdims=True)+beta);prob=back.copy()
        counts=tri[x[:,:-1],x[:,1:]];prob[:,1:]=(counts+alpha*back[:,1:])/(counts.sum(-1,keepdims=True)+alpha)
        return prob,y,m
    def score(p,y,m):
        truth=np.take_along_axis(p,y[:,:,None],axis=-1).squeeze(-1);return metrics(-np.log(truth[m]).sum(),((p.argmax(-1)==y)&m).sum(),m.sum())
    nll,b,a=min((score(*predict(val,b,a))['nll'],b,a) for b in (.1,1,5,20,100) for a in (.1,1,5,20,100));training=time.perf_counter()-start
    v=score(*predict(val,b,a));t=score(*predict(test,b,a));times=[]
    for _ in range(5):start=time.perf_counter();predict(test,b,a);times.append(time.perf_counter()-start)
    return {'validation':v,'test':t,'alpha':a,'beta':b,'training_seconds':training,'test_inference_seconds':statistics.median(times),'test_inference_trials_seconds':times,'stored_count_entries':uni.size+bi.size+tri.size,'stored_count_bytes':uni.nbytes+bi.nbytes+tri.nbytes,'scope':'Same causal evaluation blocks; bigram fallback at position zero, smoothed trigram afterwards; validation-only smoothing choice.'}


def circuit_check():
    torch.manual_seed(SEED);q=TorchQuantumFeatures().double();x=torch.randn(5,8,dtype=torch.float64,requires_grad=True);u=torch.randn(5,23,dtype=torch.float64)
    theta=q.theta.detach().numpy().copy();xn=x.detach().numpy();ref=QuantumFeatures();f=q(x);states=q.state(x).detach().numpy();feature_err=float(np.max(np.abs(f.detach().numpy()-ref.features(xn,theta))))
    state_err=max(float(np.max(np.abs(states[i]-mps_state_reference(xn[i],theta)[0]))) for i in range(len(xn)))
    (f*u).sum().backward();angle_err=float(np.max(np.abs(q.theta.grad.numpy()-AdjointQuantumFeatures().shift_gradient(xn,theta,u.numpy()))));finite=[]
    for i in range(len(xn)):
        row=[]
        for j in range(8):
            p=xn.copy();p[i,j]+=1e-6;a=ref.features(p,theta);p[i,j]-=2e-6;b=ref.features(p,theta);row.append(float(np.sum((a-b)*u.numpy())/2e-6))
        finite.append(row)
    input_err=float(np.max(np.abs(np.array(finite)-x.grad.numpy())));assert max(feature_err,state_err,angle_err)<1e-12 and input_err<1e-7
    return {'contexts':len(xn),'features_max_error_vs_GTC_QuantumFeatures':feature_err,'state_max_error_vs_GTC_MPS':state_err,'angle_gradient_max_error_vs_GTC_adjoint':angle_err,'input_gradient_max_error_vs_independent_finite_difference':input_err}


def run_arm(arm,seed,checkpoint_dir,budget):
    parts,_=data();r=ngram(parts) if arm=='ngram' else fit(arm,parts,checkpoint_dir,seed,budget)
    r['whole_process_peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;return r


def run(checkpoint_dir,seed):
    _,meta=data();arms={}
    for arm in ('hybrid','classical','ngram'):
        args=[sys.executable,str(Path(__file__).resolve()),'--arm',arm,'--seed',str(seed),'--checkpoint-dir',str(checkpoint_dir)]
        if arm=='classical':args+=['--budget',str(arms['hybrid']['matched']['training_seconds'])]
        start=time.perf_counter();p=subprocess.run(args,cwd=ROOT,text=True,capture_output=True,check=True);arms[arm]=json.loads(p.stdout);arms[arm]['isolated_subprocess_wall_seconds']=time.perf_counter()-start
        result=arms[arm].get('matched',arms[arm]);print(arm,'test',result['test'],'training seconds',result['training_seconds'],flush=True)
    assert arms['classical']['matched_batch_start_sha256']==arms['hybrid']['matched_batch_start_sha256']
    files=['src/axiom_gtc/hybrid_quantum_transformer.py','src/axiom_gtc/quantum_next_token.py','src/axiom_gtc/quantum_feature_adjoint.py','src/axiom_gtc/mps.py','benchmarks/hybrid_quantum_transformer.py','benchmarks/data/qtoken_alice_normalized.txt.gz']
    return {'source_GTC_commit':'0489402fb20371cf74e0724b807d3896e8bd1960','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'platform':platform.platform(),'seed':seed,'data':meta,'architecture':{'decoder_blocks':2,'context':CONTEXT,'model_dim':MODEL_DIM,'heads':HEADS,'first_FFN_hidden':64,'last_classical_hidden':16,'hybrid_last_FFN':'linear32->8,tanh,trainable 8q RY/CNOT expectations,linear23->32','vocab':VOCAB,'batch':BATCH},'matched_updates':UPDATES,'optimizer':'AdamW lr0.003 weight_decay.01 max_grad_norm1; same fixed random start schedule for matched updates; validation every 100 updates and at end; classical extended to hybrid active training wall or 6000 cap; test after validation selection only','circuit_check':circuit_check(),'arms':arms,'scope':'One CPU thread per isolated process, contiguous held-out public-domain character corpus, genuine causal attention, ideal numerically simulated quantum block, no physical advantage. Active optimizer wall excludes validation, total fit wall recorded; inference five matched full test-block forward repeats, no generation/hardware claim.'}

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--arm',choices=('hybrid','classical','ngram'));p.add_argument('--seed',type=int,default=SEED);p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--budget',type=float);a=p.parse_args();d=a.checkpoint_dir.resolve()
    if a.arm:
        if a.arm=='classical' and (a.budget is None or a.budget<=0):p.error('classical arm requires active training budget')
        print(json.dumps(run_arm(a.arm,a.seed,d,a.budget)))
    elif a.out:a.out.write_text(json.dumps(run(d,a.seed),indent=2)+'\n')
    else:p.error('--out or --arm required')
