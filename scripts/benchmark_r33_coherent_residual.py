"""Warm-start, full-model analytic training of new informative readouts.

All residual arms start from the same existing trained phase model and
exactly identical logits (zero additional output weights). Matched
classical, product-state, learned GELU and interference controls.
"""
from pathlib import Path
import argparse,hashlib,json,time,math,random,itertools
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
from axiom_gtc.coherent_amplitude_phase_r33 import (CoherentAmplitudeFeatures,MixedCoherentFeatures,AugmentedPhaseFeatures,all_low_weight_observables,classical_dictionary,compile_coherent,compile_classical)
from axiom_gtc.continuum_phase_features import WideContinuumPhaseFeatures,EDGES
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.continuum_causal_head import frozen_trunk
from benchmark_r4_hybrid_lifetime import data,blocks,metrics
ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'
ARMS=('incumbent','quantum','product','classical','mixed','interference-ablation','learned-gelu')
GRAPHS=(EDGES,tuple((i,(i+1)%8) for i in range(8)),((0,4),(1,5),(2,6),(3,7),(0,1),(2,3),(4,5),(6,7)))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def base_engine():
    e=WideContinuumPhaseFeatures();e.plan=PhaseProductDAG(e.plan,LIB);return e
def angles(hidden,theta,edges):
    left=np.array([i for i,j in edges]);right=np.array([j for i,j in edges]);a=np.empty((len(hidden),16));a[:,:8]=np.pi/2*hidden+theta[:8];a[:,8:]=np.pi/2*hidden[:,left]*hidden[:,right]+theta[8:];return a
def dictionary():
    q=all_low_weight_observables();c=classical_dictionary();rng=np.random.default_rng(66371)
    triples=list(itertools.combinations_with_replacement(range(32),3));num=len(q);ext=tuple(triples[i] for i in rng.choice(len(triples),num,replace=False))
    return q,c,c+ext
def evaluate_dict(a,keys,edges,mode):
    cols=[]
    for j in range(0,len(keys),24):
        group=keys[j:j+24]
        try:p=compile_classical(group,LIB) if mode=='classical' else compile_coherent(group,edges,mode=mode,library=LIB)
        except ValueError:p=compile_classical(group) if mode=='classical' else compile_coherent(group,edges,mode=mode)
        cols.append(np.concatenate([p.evaluate(a[k:k+1024]) for k in range(0,len(a),1024)]))
    return np.concatenate(cols,axis=1)
def omp_select(F,B,G,train,hold,k=23):
    # Training-only ridge residualization against incumbent features; no
    # access to validation/test labels. Score held-out *training fold*
    # improvement in first-order loss target.
    basis=np.concatenate([np.ones((len(B),1)),B],axis=1)
    fb=np.linalg.lstsq(basis[train],F[train],rcond=1e-8)[0];gb=np.linalg.lstsq(basis[train],G[train],rcond=1e-8)[0]
    f=F-basis@fb;g=G-basis@gb
    scale=np.sqrt(np.mean(f[train]*f[train],axis=0));ok=scale>1e-8;f[:,ok]/=scale[ok];f[:,~ok]=0
    ft=f[train].copy();gt=g[train].copy();selected=[]
    for i in range(k):
        norms=np.linalg.norm(ft,axis=0);scores=np.sum((ft.T@gt)**2,axis=1)/np.maximum(norms**2,1e-20);scores[norms<1e-7]=-1
        if selected:scores[selected]=-1
        v=int(np.argmax(scores))
        if scores[v]<0:raise ValueError('dictionary insufficient residual rank')
        selected.append(v);q=ft[:,v]/norms[v];ft-=q[:,None]*(q@ft)[None,:];gt-=q[:,None]*(q@gt)[None,:]
    coef=np.linalg.lstsq(f[train][:,selected],g[train],rcond=1e-7)[0]
    base=np.sum(g[hold]**2);err=np.sum((g[hold]-f[hold][:,selected]@coef)**2)
    return tuple(selected),float(1-err/base)
def discover(w,ds,seed):
    # Real pretrained model residual gradients, before any new feature weights.
    t=time.perf_counter();tx,ty,tm=ds[0];rng=np.random.default_rng(seed+875)
    idx=rng.choice(len(tx)-1,192,replace=False);m=FrozenCausalModel.__new__(FrozenCausalModel);m.w=w;e=base_engine();xs=[];zs=[]
    for i in range(0,len(idx),32):
        x,z=frozen_trunk(m,tx[idx[i:i+32]]);xs.append(x);zs.append(z)
    x,z=np.concatenate(xs).reshape(-1,32),np.concatenate(zs).reshape(-1,32)
    hidden=np.tanh(z@w['block2.ffn.input.weight'].T+w['block2.ffn.input.bias']);theta=w['block2.ffn.circuit.theta'];B=np.concatenate([e.features(hidden[i:i+1024],theta) for i in range(0,len(hidden),1024)]);r=x+B@w['block2.ffn.output.weight'].T+w['block2.ffn.output.bias']
    std=np.sqrt(r.var(1,keepdims=True)+1e-5);h=(r-r.mean(1,keepdims=True))/std
    logits=(h*w['norm.weight']+w['norm.bias'])@w['head.weight'].T+w['head.bias'];pr=np.exp(logits-logits.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True);y=ty[idx].ravel();pr[np.arange(len(y)),y]-=1
    d=(pr@w['head.weight'])*w['norm.weight'];G=-(d-d.mean(1,keepdims=True)-h*(d*h).mean(1,keepdims=True))/std
    train=np.arange(128*24);hold=np.arange(128*24,len(hidden));q,c,ce=dictionary()
    choices={k:[] for k in ('quantum','product','classical','mixed')}
    for graph in GRAPHS:
        a=angles(hidden,theta,graph);Q=evaluate_dict(a,q,graph,'entangled');P=evaluate_dict(a,q,graph,'product');C=evaluate_dict(a,ce,graph,'classical')
        for mode,F,keys in [('quantum',Q,q),('product',P,q),('classical',C,ce),('mixed',np.concatenate((Q,C[:,:len(c)]),axis=1),tuple(('q',v) for v in q)+tuple(('c',v) for v in c))]:
            sel,score=omp_select(F,B,G,train,hold);choices[mode].append(dict(edges=graph,selected=[keys[i] for i in sel],train_fold_score=score,pool_size=len(keys)))
    best={k:max(v,key=lambda x:x['train_fold_score']) for k,v in choices.items()}
    for k,v in best.items():print('discovery',k,round(v['train_fold_score'],6),v['edges'],flush=True)
    return best,dict(search=choices,training_rows=len(hidden),selection_train_rows=len(train),selection_hold_rows=len(hold),seconds=time.perf_counter()-t)
def make_arm(w,arm,discovery,seed):
    d={k:v.copy() for k,v in w.items()};b=base_engine();rng=np.random.default_rng(seed+172)
    if arm=='incumbent':engine=b
    elif arm=='learned-gelu':
        engine=b;d['block2.ffn.residual.weight']=rng.uniform(-1/math.sqrt(8),1/math.sqrt(8),(18,8));d['block2.ffn.residual.bias']=np.zeros(18);d['block2.ffn.output.weight']=np.concatenate((d['block2.ffn.output.weight'],np.zeros((32,18))),axis=1)
    else:
        config=discovery['quantum' if arm=='interference-ablation' else arm];edges=tuple(tuple(v) for v in config['edges']);obs=config['selected']
        if arm=='mixed':
            feat=MixedCoherentFeatures(tuple((k,tuple(v)) for k,v in obs),edges=edges,library=LIB)
        else:
            mode={'quantum':'entangled','product':'product','classical':'classical','interference-ablation':'interference_ablation'}[arm]
            feat=CoherentAmplitudeFeatures(tuple(tuple(v) for v in obs),edges=edges,mode=mode,library=LIB)
        engine=AugmentedPhaseFeatures(b,feat)
        d['block2.ffn.output.weight']=np.concatenate((d['block2.ffn.output.weight'],np.zeros((32,23))),axis=1)
    return AnalyticTransformer(d,engine)
def evaluate(model,ds):
    x,y,m=ds;out=np.concatenate([model.forward(x[i:i+32]) for i in range(0,len(x),32)]);return metrics(out,y,m),out
def train(w,arm,discovery,seed,ds,indices,steps,out):
    model=make_arm(w,arm,discovery,seed);opt=AdamW(model.w)
    base=make_arm(w,'incumbent',discovery,seed);err=float(np.max(abs(base.forward(ds[1][0][:16])-model.forward(ds[1][0][:16]))));assert err<1e-12
    val,_=evaluate(model,ds[1]);hist=[dict(update=0,train_seconds=0,validation=val)];best=(val['nll'],0,{k:v.copy() for k,v in model.w.items()});total=0.;recent=[];x,y,m=ds[0]
    for step,idx in enumerate(indices,1):
        tic=time.perf_counter();loss,g=model.loss_grad(x[idx],y[idx],m[idx]);lr=.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/steps))/2);opt.update(model.w,g,lr);total+=time.perf_counter()-tic;recent.append(loss)
        if step%100==0 or step==steps:
            val,_=evaluate(model,ds[1]);hist.append(dict(update=step,train_seconds=total,mean_train_nll=float(np.mean(recent[-100:])),validation=val))
            if val['nll']<best[0]:best=(val['nll'],step,{k:v.copy() for k,v in model.w.items()})
            if step%400==0:print('step',arm,step,round(val['perplexity'],5),round(total,2),flush=True)
    model.w=best[2];test,logits=evaluate(model,ds[2]);val,_=evaluate(model,ds[1]);np.savez_compressed(out,**model.w)
    clone=make_arm(w,arm,discovery,seed);clone.w=dict(np.load(out,allow_pickle=False));replay=float(np.max(abs(clone.forward(ds[2][0][:16])-model.forward(ds[2][0][:16]))));assert replay==0
    print('RESULT',arm,best[1],round(val['perplexity'],6),round(test['perplexity'],6),round(total,2),flush=True)
    return dict(arm=arm,params=sum(v.size for v in model.w.values()),best_update=best[1],train_seconds=total,validation=val,test=test,history=hist,weight_sha256=sha(out),weights_file=out.name,initial_logit_error=err,reload_logit_error=replay)
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);q.add_argument('--steps',type=int,default=800);q.add_argument('--panels',type=int,default=2);q.add_argument('--arms',default=','.join(ARMS));a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    parts,bounds=data();ds=[blocks(v) for v in parts];rows=[]
    for folder,seed in [('qtransformer-checkpoints',693201),('qtransformer-sparse-second',693202)][:a.panels]:
        print('PANEL',folder,flush=True);path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz';w={k:v.astype(float) for k,v in np.load(path,allow_pickle=False).items()}
        discovery,evidence=discover(w,ds,seed);base=make_arm(w,'incumbent',discovery,seed);before,_=evaluate(base,ds[2]);vbefore,_=evaluate(base,ds[1]);rng=np.random.default_rng(seed+100);indices=[];buf=np.empty(0,dtype=int);n=len(ds[0][0])-1
        for step in range(a.steps):
            if len(buf)<16:buf=np.concatenate((buf,rng.permutation(n)))
            indices.append(buf[:16].copy());buf=buf[16:]
        row=dict(folder=folder,seed=seed,source_sha256=sha(path),discovery=discovery,discovery_evidence=evidence,baseline={'validation':vbefore,'test':before},arms=[],presented_targets=a.steps*16*24);rows.append(row)
        for arm in a.arms.split(','):
            row['arms'].append(train(w,arm,discovery,seed,ds,indices,a.steps,a.out/f'{folder}-{arm}.npz'))
            (a.out/'receipt.json').write_text(json.dumps({'scope':'full-model analytic training; warm identical start; train-only residual geometry selection; matched classical/control arms; existing heldout regression corpus, not independently blind','steps':a.steps,'batch':16,'splits':bounds,'rows':rows},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
