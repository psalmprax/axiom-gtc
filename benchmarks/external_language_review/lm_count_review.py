import gzip,hashlib,json,math,re,time,sys
from pathlib import Path
import numpy as np
from benchmark_r4_hybrid_lifetime import data,blocks,metrics,ROOT
from benchmark_r33_coherent_residual import evaluate
from benchmark_r33_adaptive_dictionary import make_engine
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
BASE=ROOT/'benchmarks/coherent_residual_r33';OUT=Path(__file__).parent
plan=json.loads((OUT/'PREREGISTERED_PLAN.json').read_text());sha=lambda raw:hashlib.sha256(raw).hexdigest()
V=27

def pride():
    p=OUT/'pride.txt';raw=p.read_bytes();assert sha(raw)==plan['pride']['raw_sha256'];t=raw.decode('utf-8-sig');s=t.index('It is a truth universally acknowledged');e=t.index('*** END OF THE PROJECT GUTENBERG EBOOK',s)
    t=re.sub(r'\[Illustration[^\]]*\]',' ',t[s:e],flags=re.I);t=re.sub('[^a-z]+',' ',t.lower()).strip().encode('ascii')[:500000];assert len(t)==500000
    ids=np.frombuffer(t,np.uint8).astype(np.int64);ids=np.where(ids==32,0,ids-96);assert np.all((ids>=0)&(ids<27));b=(0,len(ids)*7//10,len(ids)*85//100,len(ids));return tuple(ids[a:z] for a,z in zip(b,b[1:])),b,sha(t)

def key_arrays(x,k):
    if k==0:return np.zeros_like(x)
    key=np.zeros_like(x)
    for i in range(k):
        key[:,k-1:]+=x[:,k-1-i:x.shape[1]-i]*V**i
    return key

def train_counts(ds):
    x,y,m=ds;tables=[]
    for k in range(4):
        mask=m.copy();mask[:,:max(0,k-1)]=False;key=key_arrays(x,k)[mask];t=y[mask]
        tables.append(np.bincount(key*V+t,minlength=V**(k+1)).reshape(-1,V).astype(np.uint32))
    return tables

def count_predictions(ds,tables,method,alpha):
    x,y,m=ds;p=(tables[0][0]+.5)/(tables[0][0].sum()+.5*V);p=np.tile(p,(len(x),x.shape[1],1))
    for k in range(1,4):
        ix=key_arrays(x,k)[:,k-1:];c=tables[k][ix];n=c.sum(-1,keepdims=True)
        if method=='additive':z=(c+alpha)/(n+V*alpha)
        else:z=(c+alpha*p[:,k-1:])/(n+alpha)
        p[:,k-1:]=z
    return p[m]

def pm(p,ds):
    y=ds[1][ds[2]];assert np.max(abs(p.sum(1)-1))<1e-10;loss=-np.log(p[np.arange(len(y)),y]);nll=float(loss.mean());return dict(nll=nll,perplexity=math.exp(nll),accuracy=float(np.mean(p.argmax(1)==y)),targets=len(y))

def count_eval(ds):
    counts=train_counts(ds[0]);out={'rows_observed_by_order':[int(np.count_nonzero(c.sum(1))) for c in counts],'train_target_counts_by_order':[int(c.sum()) for c in counts],'dense_uint32_table_bytes':sum(c.nbytes for c in counts),'models':{}}
    for method,alphas in [('additive',plan['count_baseline']['additive_alpha_grid']),('hierarchical',plan['count_baseline']['hierarchical_pseudocount_grid'])]:
        val=[(pm(count_predictions(ds[1],counts,method,a),ds[1]),a) for a in alphas];winner,a=min(val,key=lambda v:v[0]['nll']);out['models'][method]={'alpha':a,'validation':winner,'test':pm(count_predictions(ds[2],counts,method,a),ds[2]),'validation_grid':[{**v,'alpha':a} for v,a in val]}
    out['models']['laplace_fixed']={'alpha':1,'validation':pm(count_predictions(ds[1],counts,'additive',1),ds[1]),'test':pm(count_predictions(ds[2],counts,'additive',1),ds[2])}
    return out

def load_model(folder,source,arm):
    receipt=json.load(gzip.open(BASE/f'{source}.json.gz'));p=next(r for r in receipt['rows'] if r['folder']==folder);r=next(r for r in p['arms'] if r['arm']==arm);path=BASE/'checkpoints'/source/r['weights_file'];assert sha(path.read_bytes())==r['weight_sha256'];w=dict(np.load(path,allow_pickle=False));engine=make_engine(arm,r['keys'],r['edges']) if source=='adaptive' else None
    return AnalyticTransformer(w,engine),r

def eval_fast(m,ds):
    # Same complete target panel, streaming sum to avoid concatenating large logits.
    x,y,mask=ds;sum_loss=0.;correct=n=0;tic=time.perf_counter()
    for at in range(0,len(x),32):
        l=m.forward(x[at:at+32]);labels=y[at:at+32];valid=mask[at:at+32];q=l-l.max(-1,keepdims=True);loss=np.log(np.exp(q).sum(-1))-np.take_along_axis(q,labels[...,None],-1)[...,0];sum_loss+=float(loss[valid].sum());correct+=int(np.sum((l.argmax(-1)==labels)&valid));n+=int(valid.sum())
    return dict(nll=sum_loss/n,perplexity=math.exp(sum_loss/n),accuracy=correct/n,targets=n,seconds=time.perf_counter()-tic)

def train_transfer(model,ds,seed,steps=400):
    initial={k:v.copy() for k,v in model.w.items()};val=eval_fast(model,ds[1]);hist=[{'update':0,'validation':val}];best=(val['nll'],0,initial);x,y,m=ds[0];rng=np.random.default_rng(seed);indices=[];buf=np.empty(0,dtype=int);n=len(x)-1
    for step in range(steps):
        if len(buf)<16:buf=np.concatenate((buf,rng.permutation(n)))
        indices.append(buf[:16].copy());buf=buf[16:]
    opt=AdamW(model.w);start=time.perf_counter();presented=0
    for i,idx in enumerate(indices,1):
        loss,g=model.loss_grad(x[idx],y[idx],m[idx]);opt.update(model.w,g,.0015*(.25+.75*(1+math.cos(math.pi*(i-1)/steps))/2));presented+=int(m[idx].sum())
        if i%100==0 or i==steps:
            val=eval_fast(model,ds[1]);hist.append({'update':i,'validation':val,'train_nll_last_batch':loss});print('transfer',i,val['perplexity'],flush=True)
            if val['nll']<best[0]:best=(val['nll'],i,{k:v.copy() for k,v in model.w.items()})
    training_seconds=time.perf_counter()-start;model.w=initial;frozen_test=eval_fast(model,ds[2]);model.w=best[2];trained_test=eval_fast(model,ds[2]);return {'history':hist,'selected_update':best[1],'presented_targets':presented,'total_train_val_seconds':training_seconds,'frozen_test':frozen_test,'trained_test':trained_test}

def main():
    a,b=data();p,pb,ph=pride();ad=[blocks(v) for v in a];pd=[blocks(v) for v in p];out={'plan_sha256':sha((OUT/'PREREGISTERED_PLAN.json').read_bytes()),'source_hash':sha(Path(__file__).read_bytes()),'alice':{'bounds':b},'pride':{'bounds':pb,'normalized_sha256':ph},'neural':[]}
    def save(): (OUT/'receipt.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    for name,ds in [('alice',ad),('pride',pd)]:
        out[name]['count_baseline']=count_eval(ds);print(name,[(k,v['test']['perplexity']) for k,v in out[name]['count_baseline']['models'].items()],flush=True);save()
    for i,folder in enumerate(plan['neural']['folders']):
        for source,arm in [('adaptive','quantum'),('adaptive','product'),('adaptive','classical'),('warm','gelu-warm-expanded')]:
            model,r=load_model(folder,source,arm);v=eval_fast(model,ad[1]);t=eval_fast(model,ad[2]);assert abs(v['nll']-r['validation']['nll'])<1e-10 and abs(t['nll']-r['test']['nll'])<1e-10
            row={'folder':folder,'source':source,'arm':arm,'params':r['params'],'weights_sha256':r['weight_sha256'],'alice_validation':v,'alice_test':t};out['neural'].append(row);print('Alice',folder,arm,t['perplexity'],flush=True);save()
            if (source,arm) in [('adaptive','quantum'),('warm','gelu-warm-expanded')]:
                row['pride_transfer']=train_transfer(model,pd,2812+i);save();print('Pride',folder,arm,row['pride_transfer']['frozen_test']['perplexity'],row['pride_transfer']['trained_test']['perplexity'],flush=True)
if __name__=='__main__':main()
