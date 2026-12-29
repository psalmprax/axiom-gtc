"""Causal residual interventional audit with actual AXIOM warm models."""
import argparse,gzip,hashlib,json,time,math
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AdamW
from axiom_gtc.r37_split_chart import SplitChartFeatures
from axiom_gtc.causal_residual_intervention import CausalResidual,MODES
from axiom_gtc.r38_dependency_geometry import factor_marginals,verify_values,ripple_word
from benchmark_r33_coherent_residual import LIB
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays,BATCH
from benchmark_r37_stem_learned_composition import kernel,primitive_rows,primitive_inputs
from benchmark_r39_proof_training import generate,dh
from benchmark_r38_dependency_geometry import metrics

def evaluate(model,rows):
    t,k=kernel(model);total={'words':0,'word_hits':0,'bit_hits':0,'nll_sum':0.};err=[]
    for e,x in rows:
        p=factor_marginals(e,x,k);truth=verify_values(e,x);assert np.array_equal(truth,ripple_word(e,x));m=metrics(p,truth)
        for key in total:total[key]+=m[key]
        err.append({'word_hits':m['word_hits'],'bit_hits':m['bit_hits'],'nll_sum':m['nll_sum'],'words':m['words']})
    total.update(word_accuracy=total['word_hits']/total['words'],bit_accuracy=total['bit_hits']/(3*total['words']),nll=total['nll_sum']/total['words'])
    return total,err,t,k

def make_model(panel,receipt,design,mode):
    m=from_common(panel,'common-quantum-split',receipt['discovery'])[0]
    cfg=receipt['discovery']['quantum'];obs=tuple(tuple(v) for v in cfg['keys']);edges=tuple(tuple(v) for v in cfg['edges'])
    old=m.engine;res=CausalResidual(obs,edges,design,mode,library=LIB)
    m.engine=SplitChartFeatures(old.base,res)
    return m,{'edges':edges,'observables':obs,'zero_channels':res.zero_channels,'terms':res.terms,
              'native_chunks':sum(p.lib is not None for p in res.plans),'chunks':len(res.plans)}

def paired_effect(a,b,seed):
    # Expression-cluster bootstrap, stratified by six known families.
    rng=np.random.default_rng(seed);a=np.array([[r['word_hits']/r['words'],r['bit_hits']/(3*r['words']),r['nll_sum']/r['words']] for r in a]);b=np.array([[r['word_hits']/r['words'],r['bit_hits']/(3*r['words']),r['nll_sum']/r['words']] for r in b])
    d=(a-b).reshape(6,8,3);indices=rng.integers(0,8,(4000,6,8));runs=d[np.arange(6)[None,:,None],indices].mean((1,2))
    names=('word_accuracy_difference','bit_accuracy_difference','nll_difference');v=d.mean((0,1))
    return {name:{'estimate':float(v[j]),'ci95':[float(q) for q in np.quantile(runs[:,j],[.025,.975])]} for j,name in enumerate(names)}

def effects(arms,seed):
    m={r['mode']:r['heldout_expression_metrics'] for r in arms}
    return {a+'-'+b:paired_effect(m[a],m[b],seed) for a,b in (('E','C'),('C','P'),('C','D'),('E','P'),('D','P'))}

def train(m,train,ids,val,hold,out,mode,initial_lr=.001):
    opt=AdamW(m.w);v,_,_,_=evaluate(m,val);history=[{'step':0,'val':v}];best=(v['nll'],0,{k:x.copy() for k,x in m.w.items()});elapsed=0.
    for step,index in enumerate(ids,1):
        tic=time.perf_counter();loss,g=m.loss_grad(train[0][index],train[1][index],train[2][index])
        lr=initial_lr*(.25+.75*(1+math.cos(math.pi*(step-1)/len(ids)))/2);opt.update(m.w,g,lr);elapsed+=time.perf_counter()-tic
        if step%100==0 or step==len(ids):
            v,_,_,_=evaluate(m,val);history.append({'step':step,'val':v})
            if v['nll']<best[0]:best=(v['nll'],step,{k:x.copy() for k,x in m.w.items()})
    m.w=best[2];result,per,t,k=evaluate(m,hold)
    p=np.asarray(t).ravel();y=train[1][:,-1]-1;primitive_accuracy=float(np.mean((p>=.5)==y))
    np.savez_compressed(out,**m.w);assert all(np.array_equal(v,np.load(out,allow_pickle=False)[key]) for key,v in m.w.items())
    return {'mode':mode,'weights_file':out.name,'weights_sha256':sha(out),'kernel_sha256':hashlib.sha256(t.astype('<f8').tobytes()).hexdigest(),
      'params':sum(v.size for v in m.w.values()),'updates':len(ids),'target_presentations':len(ids)*BATCH,'best_step':best[1],
      'primitive_accuracy':primitive_accuracy,'heldout':result,'heldout_expression_metrics':per,'validation_history':history,'training_seconds':elapsed}

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');q.add_argument('--steps',type=int,default=600);q.add_argument('--lr',type=float,default=.001);q.add_argument('--seedoffset',type=int,default=0);q.add_argument('--skip-fixed',action='store_true');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));train=arrays(primitive_rows());result={'steps':a.steps,'initial_lr':a.lr,'seedoffset':a.seedoffset,'panels':[]}
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        val=[q for j,q in enumerate(generate(41005+i+a.seedoffset,True)) if j%8<2];hold=generate(41007+i+a.seedoffset,True);assert not {e for e,x in val}&{e for e,x in hold}
        rng=np.random.default_rng(41100+i+a.seedoffset);ids=[];buf=np.empty(0,dtype=int)
        for step in range(a.steps):
            if len(buf)<BATCH:buf=np.concatenate((buf,rng.permutation(len(train[0]))))
            ids.append(buf[:BATCH].copy());buf=buf[BATCH:]
        panel={'panel':i,'val_sha256':dh(val),'heldout_sha256':dh(hold),'indices_sha256':hashlib.sha256(np.array(ids).astype('<i8').tobytes()).hexdigest(),'fixed':[],'designs':[]};result['panels'].append(panel)
        prior=json.loads((ROOT/'benchmarks/r40_stem'/f'training-{i}.json').read_text())['panels'][0]
        row=next(x for x in prior['arms'] if x['arm']=='common-quantum-split');ref=next(m for m in row['modes'] if m['mode']=='primitive')
        weight_path=ROOT/'benchmarks/r40_stem'/ref['weights_file'];assert sha(weight_path)==ref['weights_sha256']
        old=from_common(master['rows'][i],'common-quantum-split',r['discovery'])[0];old.w=dict(np.load(weight_path,allow_pickle=False))
        reference=old.forward(primitive_inputs()[:16])
        for mode in (() if a.skip_fixed else MODES):
            m,cfg=make_model(master['rows'][i],r,'zz',mode);m.w=dict(np.load(weight_path,allow_pickle=False));res,per,t,k=evaluate(m,hold)
            err=float(np.max(abs(m.forward(primitive_inputs()[:16])-reference)))
            if mode=='E':assert err<1e-10
            panel['fixed'].append({'mode':mode,'source_sha256':sha(weight_path),'heldout':res,'heldout_expression_metrics':per,'logit_delta_from_original':err,'config':cfg})
            print('FIXED',i,mode,res['word_accuracy'],res['nll'],cfg['zero_channels'],flush=True)
        if panel['fixed']:panel['fixed_effects']=effects(panel['fixed'],41200+i)
        # Exact identical logits at start because residual output weights are zero.
        warm=from_common(master['rows'][i],'common-quantum-split',r['discovery'])[0];init=warm.forward(train[0][:16]);init_sha=hashlib.sha256(b''.join(v.astype('<f8').tobytes() for v in warm.w.values())).hexdigest();panel['warm_weight_bytes_sha256']=init_sha
        for design in ('zz','interleaved'):
            group={'design':design,'arms':[]};panel['designs'].append(group)
            for mode in MODES:
                m,cfg=make_model(master['rows'][i],r,design,mode)
                assert hashlib.sha256(b''.join(v.astype('<f8').tobytes() for v in m.w.values())).hexdigest()==init_sha
                delta=float(np.max(abs(m.forward(train[0][:16])-init)));assert delta<1e-12
                out=a.out/f'panel{i}-{design}-{mode}.npz';res=train_model(m,train,ids,val,hold,out,mode,a.lr)
                res.update(config=cfg,initial_logit_error=delta);group['arms'].append(res)
                print('TRAIN',i,design,mode,res['heldout']['word_accuracy'],res['heldout']['nll'],res['best_step'],cfg['zero_channels'],res['training_seconds'],flush=True)
                if len(group['arms'])==4:group['effects']=effects(group['arms'],41300+i)
                (a.out/f'receipt-{a.panels.replace(",","-")}.json.gz').write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
# Avoid shadowing train tuple with the training function.
train_model=train
if __name__=='__main__':main()
