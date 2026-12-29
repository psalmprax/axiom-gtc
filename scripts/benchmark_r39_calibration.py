"""Small learned calibration layer optimized through proof-DAG likelihood."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import factor_marginals,verify_values,ripple_word
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays
from benchmark_r37_stem_learned_composition import kernel,primitive_rows
from benchmark_r38_dependency_geometry import metrics

def calibrated(t,s):
    t=np.clip(t,1e-12,1-1e-12);logits=np.log(t/(1-t))*np.exp(s[:,None,None,None])
    q=1/(1+np.exp(-np.clip(logits,-40,40)))
    words=np.array(list(__import__('itertools').product((0,1),repeat=3)))
    p=np.prod(np.where(words[None,None,None,:,:],q[:,:,:,None,:],1-q[:,:,:,None,:]),axis=-1)
    assert np.max(abs(p.sum(-1)-1))<1e-12
    return q,p

def fit(t,train,mode):
    y=arrays(primitive_rows())[1][:,-1]-1
    prepared=[]
    for e,x in train:
        z=verify_values(e,x);assert np.array_equal(z,ripple_word(e,x));prepared.append((e,x,z))
    def obj(s):
        q,p=calibrated(t,s)
        if mode=='primitive':return float(-np.log(np.clip(np.where(y,q.ravel(),1-q.ravel()),1e-12,1)).mean())
        total=0.;n=0
        for e,x,z in prepared:
            pred=factor_marginals(e,x,p);total-=np.log(np.clip(pred[np.arange(len(z)),z],1e-12,1)).sum();n+=len(z)
        return float(total/n)
    s=np.zeros(6);best=obj(s);hist=[best];calls=1
    for step in [0.5]*4+[0.25]*4+[0.125]*4:
        for i in range(6):
            options=[(best,s.copy())]
            for sign in (-1,1):
                q=s.copy();q[i]=np.clip(q[i]+step*sign,-1,3);v=obj(q);calls+=1;options.append((v,q))
            best,s=min(options,key=lambda r:r[0]);hist.append(best)
    assert calls==145 and all(b<=a+1e-12 for a,b in zip(hist,hist[1:]))
    return s,hist,calls

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    train=[(e,x[:16]) for i,(e,x) in enumerate(generate(39009)) if i%8<3];hold=generate(39010,True)
    result={'train_sha256':dh(train),'holdout_sha256':dh(hold),'train_expressions':len(train),'heldout_expressions':len(hold),'panels':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            before=assess(hold,k);rr={'arm':arm['arm'],'source_sha256':sha(w),'before':before,'modes':[]};panel['arms'].append(rr)
            for mode in ('primitive','proof_graph'):
                start=time.perf_counter();s,hist,calls=fit(t,train,mode);elapsed=time.perf_counter()-start
                tq,pk=calibrated(t,s);after=assess(hold,pk);save=a.out/f'calibration-panel{i}-{arm["arm"]}-{mode}.npz';np.savez_compressed(save,log_scales=s)
                assert np.array_equal(np.load(save,allow_pickle=False)['log_scales'],s)
                res={'mode':mode,'scales':s.tolist(),'objective_trace':hist,'objective_calls':calls,'after':after,'seconds':elapsed,'weights_file':save.name,'weights_sha256':sha(save),'kernel_sha256':hashlib.sha256(tq.astype('<f8').tobytes()).hexdigest()}
                rr['modes'].append(res);print(i,arm['arm'],mode,before['word_accuracy'],after['word_accuracy'],before['nll'],after['nll'],elapsed,flush=True)
                (a.out/f'calibration-{a.panels.replace(",","-")}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
