"""Low-LR guarded proof feedback; block rejection restores optimizer and model."""
import argparse,copy,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AdamW
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays,BATCH
from benchmark_r37_stem_learned_composition import kernel,primitive_rows

def run(model,train,val,hold,mode,seed,out):
    tx,ty,tm=arrays(primitive_rows());rng=np.random.default_rng(seed);hard_rng=np.random.default_rng(seed+80000)
    t,k=kernel(model);best=assess(val,k);initial=best.copy();opt=AdamW(model.w);audit=[];idx=[];start=time.perf_counter();accepted=0
    original={key:v.copy() for key,v in model.w.items()}
    for block in range(12):
        t,k=kernel(model);tr,weights,counts=assess(train,k,True,t)
        if weights.sum()>0:weights/=weights.sum()
        else:weights[:]=1/len(weights)
        saved={key:v.copy() for key,v in model.w.items()};m0=copy.deepcopy(opt.m);v0=copy.deepcopy(opt.v);step0=opt.step
        for _ in range(25):
            ids=rng.choice(len(tx),BATCH,replace=True);sampled=hard_rng.choice(len(tx),BATCH//2,replace=True,p=weights)
            if mode=='feedback':ids[BATCH//2:]=sampled
            idx.append(ids.copy());loss,g=model.loss_grad(tx[ids],ty[ids],tm[ids]);opt.update(model.w,g,.00015)
        tt,kk=kernel(model);candidate=assess(val,kk)
        admit=candidate['word_hits']>=best['word_hits'] and candidate['nll']<best['nll']-1e-12
        if admit:best=candidate;accepted+=25
        else:model.w=saved;opt.m=m0;opt.v=v0;opt.step=step0
        audit.append({'block':block,'admitted':bool(admit),'validation_candidate':candidate,'validation_retained':best.copy(),
            'trace_hits':int(counts.sum()),'hard_rows':int(np.sum(weights>0)),'counts_sha256':hashlib.sha256(counts.astype('<f8').tobytes()).hexdigest()})
    t,k=kernel(model);after=assess(hold,k);final_weights={key:v.copy() for key,v in model.w.items()}
    np.savez_compressed(out,**final_weights);weight_sha=sha(out)
    clone=dict(np.load(out,allow_pickle=False));assert all(np.array_equal(clone[key],v) for key,v in final_weights.items())
    # Starting heldout evaluation is deferred until the final checkpoint selection.
    model.w=original;t0,k0=kernel(model);before=assess(hold,k0);model.w=final_weights
    return {'mode':mode,'weights_file':out.name,'weights_sha256':weight_sha,'kernel_sha256':hashlib.sha256(t.astype('<f8').tobytes()).hexdigest(),
           'sample_sha256':hashlib.sha256(np.array(idx).astype('<i8').tobytes()).hexdigest(),'attempted_updates':300,'accepted_updates':accepted,'target_presentations':300*BATCH,'params':sum(v.size for v in model.w.values()),
           'validation_initial':initial,'validation_final':best,'before':before,'after':after,'audit':audit,'elapsed':time.perf_counter()-start}

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw=generate(39006);train=[r for i,r in enumerate(raw) if i%8<6];val=[r for i,r in enumerate(raw) if i%8>=6];hold=generate(39005,True)
    assert not {e for e,x in train}&{e for e,x in val+hold} and not {e for e,x in val}&{e for e,x in hold}
    result={'train_sha256':dh(train),'val_sha256':dh(val),'holdout_sha256':dh(hold),'train_expressions':len(train),'validation_expressions':len(val),'heldout_expressions':len(hold),'panels':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];rr={'arm':arm['arm'],'source_sha256':sha(w),'modes':[]};panel['arms'].append(rr)
            for mode in ('uniform','feedback'):
                model=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
                model.w=dict(np.load(w,allow_pickle=False));t,k=kernel(model);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
                res=run(model,train,val,hold,mode,39060+i,a.out/f'guarded-panel{i}-{arm["arm"]}-{mode}.npz');rr['modes'].append(res)
                print('ARM',i,arm['arm'],mode,res['accepted_updates'],res['before']['word_accuracy'],res['after']['word_accuracy'],res['after']['nll'],res['elapsed'],flush=True)
                (a.out/f'guarded-{a.panels.replace(",","-")}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
