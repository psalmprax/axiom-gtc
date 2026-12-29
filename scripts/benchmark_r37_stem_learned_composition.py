"""Model-derived primitive probabilities + exact finite compositional routing."""
import argparse,hashlib,gzip,json,itertools,math,time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AdamW
from benchmark_r37_stem_composition import (ROOT,OPS,STEPS,BATCH,dataset,arrays,metrics,labels_logits,
                           from_archived,from_common,discover,sha,prompt)
def primitive_rows():
    return [(x,'i',a,b,0,k) for x in OPS for a,b,k in itertools.product(range(8),range(8),range(3))]
def primitive_inputs():
    # Build inference batch from grammar only. Never access a label.
    from benchmark_r37_stem_composition import ALPHABET
    rows=primitive_rows()
    return np.array([[ALPHABET.index(c) for c in prompt(r)] for r in rows],np.int64)
def kernel(model):
    x=primitive_inputs()
    logits=np.concatenate([model.forward(x[i:i+BATCH])[:,-1,1:3] for i in range(0,len(x),BATCH)])
    l=logits-logits.max(axis=1,keepdims=True);q=np.exp(l);q/=q.sum(1,keepdims=True)
    table=q[:,1].reshape(len(OPS),8,8,3)
    words=np.array(list(itertools.product((0,1),repeat=3)))
    # This operation is a probability product, not physical amplitudes.
    p=np.prod(np.where(words[None,None,None,:,:],table[:,:,:,None,:],1-table[:,:,:,None,:]),axis=-1)
    assert np.max(abs(p.sum(-1)-1))<1e-12
    return table,p
def composed_prob(table,p,rows):
    # Independent evaluator consumes only learned probabilities and prompt fields.
    idx={o:i for i,o in enumerate(OPS)}
    y=[]
    for o1,o2,a,b,c,k in rows:
        prob=p[idx[o1],a,b]@table[idx[o2],:,c,k]
        y.append(prob)
    q=np.array(y);assert np.isfinite(q).all() and np.min(q)>=-1e-12 and np.max(q)<=1+1e-12
    q=np.clip(q,0,1)
    return np.stack((1-q,q),axis=1)
def slow_composed(table,rows):
    # Independent product over binary latent assignments, no target calculator.
    idx={o:i for i,o in enumerate(OPS)};out=[]
    for o1,o2,a,b,c,k in rows:
        t=table[idx[o1],a,b];p=0.
        for z in range(8):
            mass=1.
            for j in range(3):mass*=t[j] if ((z>>(2-j))&1) else 1-t[j]
            p+=mass*table[idx[o2],z,c,k]
        out.append(p)
    return np.array(out)
def direct_binary(m,d,rows):
    logits=np.concatenate([m.forward(d[0][i:i+BATCH])[:,-1,1:3] for i in range(0,len(rows),BATCH)])
    z=logits-logits.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    return metrics(labels_logits(p),rows,d[1][:,-1])
def evaluate_kernel(table,p,d,rows):
    q=composed_prob(table,p,rows)
    err=float(np.max(abs(q[:,1]-slow_composed(table,rows))))
    assert err<1e-12
    return metrics(labels_logits(q),rows,d[1][:,-1]),err
def run(panel,arm,raw,ds,train_idx,out,discovery=None):
    m,path,config,ref=from_common(panel,arm,discovery) if arm.startswith("common-") else from_archived(panel,arm)
    err=float(np.max(abs(m.forward(ds[1][0][:16])-ref.forward(ds[1][0][:16]))));assert err<1e-10
    prim=primitive_rows();train=arrays(prim);assert all(r in set(raw[0]) for r in prim)
    def score():
        table,p=kernel(m);return evaluate_kernel(table,p,ds[1],raw[1])[0]
    v0=score();best=(v0['nll'],0,{k:v.copy() for k,v in m.w.items()});hist=[dict(step=0,validation=v0)]
    opt=AdamW(m.w);elapsed=0
    for step,ids in enumerate(train_idx,1):
        t=time.perf_counter();loss,g=m.loss_grad(train[0][ids],train[1][ids],train[2][ids]);opt.update(m.w,g,.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/STEPS))/2));elapsed+=time.perf_counter()-t
        if step%200==0:
            val=score();hist.append(dict(step=step,validation=val))
            if val['nll']<best[0]:best=(val['nll'],step,{k:v.copy() for k,v in m.w.items()})
    m.w=best[2];t=time.perf_counter();table,p=kernel(m);kernel_seconds=time.perf_counter()-t
    results={};max_error=0.
    for name,d,rows in zip(('validation','test','ood'),ds[1:],raw[1:]):
        z,er=evaluate_kernel(table,p,d,rows);max_error=max(max_error,er);results[name]={'composed':z,'direct_binary':direct_binary(m,d,rows)}
    prim_acc=float(np.mean((table.ravel()>=.5)==(train[1][:,-1]-1)))
    save=out/f'{panel["folder"]}-{arm}.npz';np.savez_compressed(save,**m.w)
    clone=(from_common(panel,arm,discovery)[0] if arm.startswith("common-") else from_archived(panel,arm)[0]);clone.w=dict(np.load(save,allow_pickle=False));tt,pp=kernel(clone);replay=float(np.max(abs(tt-table)));assert replay<1e-12
    res=dict(arm=arm,params=sum(v.size for v in m.w.values()),updates=STEPS,target_presentations=STEPS*BATCH,best_step=best[1],training_seconds=elapsed,primitive_prompts=len(prim),primitive_seen_accuracy=prim_acc,kernel_seconds=kernel_seconds,kernel_sha256=hashlib.sha256(table.astype('<f8').tobytes()).hexdigest(),weight_sha256=sha(save),weights_file=save.name,source_sha256=sha(path),source_path=str(path.relative_to(ROOT)),config=config,history=hist,reload_kernel_error=replay,marginalization_error=max_error,**results)
    print('COMPOSE',panel['folder'],arm,'primitive',round(prim_acc,4),'test',round(results['test']['composed']['accuracy'],4),'ood',round(results['ood']['composed']['accuracy'],4),'direct',round(results['ood']['direct_binary']['accuracy'],4),'sec',round(elapsed,2),flush=True)
    return res
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');q.add_argument('--arms',default='quantum-split,quantum-tied,classical-split,product-split,gelu-matched');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw=dataset();ds=[arrays(q) for q in raw];master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    receipt=dict(scope='primitive-only training; model-derived probabilities; exact known grammar composition; no table labels in inference',split_sha256=hashlib.sha256(json.dumps(raw).encode()).hexdigest(),rows=[])
    for k in map(int,a.panels.split(',')):
        panel=master['rows'][k];rng=np.random.default_rng(37100+k);idx=[];buf=np.empty(0,int)
        for step in range(STEPS):
            if len(buf)<BATCH:buf=np.concatenate((buf,rng.permutation(len(primitive_rows()))))
            idx.append(buf[:BATCH].copy());buf=buf[BATCH:]
        row=dict(folder=panel['folder'],seed=37100+k,arms=[],index_sha256=hashlib.sha256(np.array(idx).tobytes()).hexdigest());receipt['rows'].append(row)
        for arm in a.arms.split(','):
            if arm.startswith('common-') and 'discovery' not in row:
                t=time.perf_counter();w=dict(np.load(ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{panel["folder"]}-wide-phase.npz',allow_pickle=False));d,e=discover(w,[arrays(primitive_rows())],37100+k);row.update(discovery=d,discovery_evidence=e,discovery_seconds=time.perf_counter()-t)
            row['arms'].append(run(panel,arm,raw,ds,idx,a.out,row.get('discovery')))
            (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
