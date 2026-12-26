"""Pinned held-out next-character experiment with matched classical controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,context_features,mps_state_reference,ANGLES,FEATURES,VOCAB,QUBITS

ROOT=Path(__file__).resolve().parents[1]
CORPUS=ROOT/'benchmarks/data/qtoken_alice_normalized.txt.gz'
TEXT_SHA='d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0'
GZIP_SHA='ab11b95e6c0150df76bad018f6f6593c6f361a2b0a72f04778403d2c7d736eed'
ALPHABET=' abcdefghijklmnopqrstuvwxyz'
SEED=261226;EPOCHS=24;MLP_EXTENDED=192;LR=.03


def data():
    blob=CORPUS.read_bytes();text=gzip.decompress(blob)
    if hashlib.sha256(blob).hexdigest()!=GZIP_SHA or hashlib.sha256(text).hexdigest()!=TEXT_SHA:raise ValueError('corpus hash mismatch')
    token=np.array([ALPHABET.index(c) for c in text.decode('ascii')],dtype=np.int16)
    boundaries=(0,len(token)*7//10,len(token)*85//100,len(token));out=[]
    for lo,hi in zip(boundaries,boundaries[1:]):
        part=token[lo:hi].astype(np.int32);idx=part[:-2]*VOCAB+part[1:-1];target=part[2:]
        count=np.bincount(idx*VOCAB+target,minlength=VOCAB**3).reshape(VOCAB**2,VOCAB)
        seen=np.flatnonzero(count.sum(1));contexts=np.stack((seen//VOCAB,seen%VOCAB),axis=1)
        out.append((contexts,context_features(contexts),count[seen].astype(float)))
    return out,{'alphabet':ALPHABET,'source':'https://www.gutenberg.org/cache/epub/11/pg11.txt','source_raw_sha256':'01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e','normalized_sha256':TEXT_SHA,'gzip_sha256':GZIP_SHA,'normalized_chars':len(token),'boundaries':list(boundaries),'partition_targets':[int(s[2].sum()) for s in out],'unique_contexts':[len(s[0]) for s in out],'scope':'Contiguous 70/15/15 partitions, character pairs within partitions only; ASCII lowercase plus collapsed nonletters to spaces; no cross-partition windows.'}


def softmax(logits):
    l=logits-logits.max(axis=1,keepdims=True);e=np.exp(l);return e/e.sum(axis=1,keepdims=True)


def metric(p,count):
    n=count.sum();nll=float(-np.sum(count*np.log(np.maximum(p,1e-300)))/n)
    accuracy=float(count[np.arange(len(count)),p.argmax(axis=1)].sum()/n)
    return {'nll':nll,'perplexity':math.exp(nll),'accuracy':accuracy,'targets':int(n)}


def adam(params,grads,m,v,step):
    for p,g,a,b in zip(params,grads,m,v):
        a *= .9;a += .1*g;b *= .999;b += .001*g*g
        p -= LR*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)


def infer_time(f):
    t=[];p=None
    for _ in range(5):
        start=time.perf_counter();p=f();t.append(time.perf_counter()-start)
    return p,statistics.median(t),t


def train(arm,sets,seed):
    rng=np.random.default_rng(seed);(_,x,y),(_,vx,vy),(_,tx,ty)=sets
    if arm=='quantum':
        q=QuantumFeatures();params=[rng.normal(0,.2,ANGLES),rng.normal(0,.1,(FEATURES,VOCAB)),np.zeros(VOCAB)]
        def forward(x,p,noise=0.):return softmax(q.features(x,p[0],readout_noise=noise)@p[1]+p[2])
        def gradient(x,y,p):
            f=q.features(x,p[0]);probs=softmax(f@p[1]+p[2]);g=(probs*y.sum(1,keepdims=True)-y)/y.sum()
            return [q.shift_gradient(x,p[0],g@p[1].T),f.T@g,g.sum(0)]
        epochs=EPOCHS
    else:
        params=[rng.normal(0,.2,(QUBITS,18)),np.zeros(18),rng.normal(0,.1,(18,VOCAB)),np.zeros(VOCAB)]
        def forward(x,p,noise=0.):return softmax(np.tanh(x@p[0]+p[1])@p[2]+p[3])
        def gradient(x,y,p):
            h=np.tanh(x@p[0]+p[1]);probs=softmax(h@p[2]+p[3]);g=(probs*y.sum(1,keepdims=True)-y)/y.sum();dh=(g@p[2].T)*(1-h*h)
            return [x.T@dh,dh.sum(0),h.T@g,g.sum(0)]
        epochs=MLP_EXTENDED
    m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params]
    best=None;bestval=float('inf');history=[];matched=None;start=time.perf_counter();matched_seconds=None
    for epoch in range(1,epochs+1):
        grads=gradient(x,y,params);adam(params,grads,m,v,epoch)
        vl=metric(forward(vx,params),vy)['nll'];history.append(vl)
        if vl<bestval:bestval=vl;best=[p.copy() for p in params];best_epoch=epoch
        if epoch==EPOCHS:matched=(best_epoch,bestval,[p.copy() for p in best]);matched_seconds=time.perf_counter()-start
    elapsed=time.perf_counter()-start
    def evaluate(checkpoint,training_seconds):
        ep,vl,p=checkpoint;pred,its,trials=infer_time(lambda:forward(tx,p));results={'selected_epoch':ep,'validation_nll':vl,'train':metric(forward(x,p),y),'test':metric(pred,ty),'parameters':sum(a.size for a in p),'parameter_bytes':sum(a.nbytes for a in p),'train_seconds':training_seconds,'test_unique_context_inference_seconds':its,'test_inference_trials_seconds':trials,'checkpoint':[a.tolist() for a in p]}
        if arm=='quantum':
            results['measurement_flip_sensitivity']={str(noise):metric(forward(tx,p,noise),ty) for noise in (.01,.05,.1)}
            results['readout_noise_scope']='Analytic independent measurement-result flips of each measured Pauli; no finite shots, gate noise, error correction or physical claim.'
        return results
    result=evaluate(matched,matched_seconds)
    if arm=='mlp':result['extended']=evaluate((best_epoch,bestval,best),elapsed)
    result['validation_history_nll']=history
    return result


def ngram(sets):
    (ctx,_,counts),(vc,_,vy),(tc,_,ty)=sets
    start=time.perf_counter();triple=np.zeros((VOCAB,VOCAB,VOCAB));triple[ctx[:,0],ctx[:,1]]=counts
    bigram=triple.sum(axis=0);unigram=bigram.sum(axis=0)
    def predict(c,beta,alpha):
        u=(unigram+1)/(unigram.sum()+VOCAB);b=bigram[c[:,1]];back=(b+beta*u)/(b.sum(1,keepdims=True)+beta)
        t=triple[c[:,0],c[:,1]];return (t+alpha*back)/(t.sum(1,keepdims=True)+alpha)
    best=min((metric(predict(vc,b,a),vy)['nll'],b,a) for b in (.1,1,5,20,100) for a in (.1,1,5,20,100))
    elapsed=time.perf_counter()-start;vl,b,a=best;test,its,trials=infer_time(lambda:predict(tc,b,a))
    return {'validation_nll':vl,'alpha':a,'beta':b,'train':metric(predict(ctx,b,a),counts),'test':metric(test,ty),'stored_count_entries':triple.size+bigram.size+unigram.size,'stored_count_bytes':triple.nbytes+bigram.nbytes+unigram.nbytes,'train_seconds':elapsed,'test_unique_context_inference_seconds':its,'test_inference_trials_seconds':trials,'scope':'Interpolated smoothed character trigram with validation-only grid selection; count table larger than trainable parameter-matched models.'}


def check_circuit(seed):
    rng=np.random.default_rng(seed);q=QuantumFeatures();x=context_features(rng.integers(0,VOCAB,size=(5,2)));theta=rng.normal(size=ANGLES);s=q.state(x,theta);err=discard=0.;sizes=[]
    for i in range(len(x)):
        state,n,d=mps_state_reference(x[i],theta);err=max(err,float(np.max(np.abs(s[i]-state))));discard=max(discard,d);sizes.append(n)
    assert err<1e-12 and discard<1e-12
    u=rng.normal(size=(len(x),FEATURES));g=q.shift_gradient(x,theta,u);fd=[]
    for j in range(ANGLES):
        p=theta.copy();p[j]+=1e-6;a=q.features(x,p);p[j]-=2e-6;b=q.features(x,p);fd.append(np.sum(u*(a-b))/(2e-6))
    derivative=float(np.max(np.abs(g-fd)));assert derivative<1e-7
    return {'existing_GTC_MPS_comparisons':len(x),'max_phase_sensitive_statevector_error':err,'max_MPS_discarded_norm':discard,'MPS_stored_complex_coefficients':sizes,'batched_dense_real_coefficients_per_context':1<<QUBITS,'parameter_shift_vs_finite_difference_max_error':derivative}


def arm_run(arm,seed):
    sets,meta=data();r=ngram(sets) if arm=='ngram' else train(arm,sets,seed)
    r['whole_process_peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;r['seed']=seed
    return r


def run():
    sets,meta=data();arms={}
    for arm in ('ngram','mlp','quantum'):
        start=time.perf_counter();p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--arm',arm,'--seed',str(SEED)],cwd=ROOT,text=True,capture_output=True,check=True);arms[arm]=json.loads(p.stdout);arms[arm]['isolated_subprocess_wall_seconds']=time.perf_counter()-start
        print(arm,'test',arms[arm]['test'],'training seconds',arms[arm]['train_seconds'],flush=True)
    files=['src/axiom_gtc/quantum_next_token.py','src/axiom_gtc/mps.py','benchmarks/quantum_next_token.py','benchmarks/data/qtoken_alice_normalized.txt.gz']
    return {'source_GTC_commit':'d467f438aa562beb48e2ee146064e439bff92bea','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'data':meta,'seed':SEED,'epochs_matched':EPOCHS,'classical_extended_epochs':MLP_EXTENDED,'optimizer':'full-batch Adam, learning rate .03, validation checkpoint selection, matched 24 updates for quantum and MLP','qubits':QUBITS,'quantum_feature_count':FEATURES,'quantum_circuit_angles':ANGLES,'circuit_check':check_circuit(SEED),'arms':arms,'scope':'Single seed, 8 simulated qubits, character rather than language-model subword tokens, two-character contexts, ideal numerical statevector training with existing MPS cross-checks, no physical or general model speed claim. Inference times matched unique contexts, five repeats. Linux subprocess RSS includes Python/NumPy runtime.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--arm',choices=('ngram','mlp','quantum'));p.add_argument('--seed',type=int,default=SEED);a=p.parse_args()
    if a.arm:print(json.dumps(arm_run(a.arm,a.seed)))
    elif a.out:a.out.write_text(json.dumps(run(),indent=2)+'\n')
    else:p.error('--out or --arm required')
