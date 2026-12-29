"""Frozen synthetic primitive-composition benchmark for actual R33/R6 checkpoints."""
import argparse,hashlib,gzip,json,itertools,math,time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
from axiom_gtc.r37_split_chart import SplitChartFeatures,initial_chart
from axiom_gtc.coherent_amplitude_phase_r33 import ChunkedDictionaryFeatures,AugmentedPhaseFeatures
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.continuum_causal_head import frozen_trunk
from benchmark_r33_coherent_residual import ROOT,LIB,base_engine,dictionary,omp_select,evaluate_dict,angles,GRAPHS
from benchmark_r33_adaptive_dictionary import make_engine

ALPHABET=' abcdefghijklmnopqrstuvwxyz'
OPS='xaonps'
UNSEEN={('x','a'),('a','o'),('o','n'),('n','p'),('p','s'),('s','x')}
T=18
STEPS=1200
BATCH=32
DS_SEED=37011
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def op(kind,a,b):
    if kind=='x':return a^b
    if kind=='a':return a&b
    if kind=='o':return a|b
    if kind=='n':return 7^(a^b)
    if kind=='p':return (a+b)&7
    if kind=='s':return (a-b)&7
    if kind=='i':return a
    raise ValueError(kind)
def word(a):return format(a,'03b').translate(str.maketrans('01','ab'))
def prompt(row):
    x,y,a,b,c,k=row
    return f'{word(a)} {x} {word(b)} {y} {word(c)} {"cde"[k]} '
def answer(row):
    x,y,a,b,c,k=row
    return (op(y,op(x,a,b),c)>>(2-k))&1
def independent_parser(s):
    a,x,b,y,c,k=s.split()
    # independent bit-by-bit parser, then arithmetic ripple via integer sum/difference
    A,B,C=[[int(v=='b') for v in w] for w in (a,b,c)]
    def f(kind,u,v):
        if kind=='i':return list(u)
        if kind=='a':return [i*j for i,j in zip(u,v)]
        if kind=='o':return [int(i+j>0) for i,j in zip(u,v)]
        if kind=='x':return [(i+j)%2 for i,j in zip(u,v)]
        if kind=='n':return [1-(i+j)%2 for i,j in zip(u,v)]
        carry=0;z=[]
        if kind=='s':v=[1-i for i in v];carry=1
        for i,j in zip(u[::-1],v[::-1]):
            s=i+j+carry;z.append(s%2);carry=s//2
        return z[::-1]
    return f(y,f(x,A,B),C)['cde'.index(k)]
def bin_id(t):
    return int(hashlib.sha256(('R37-TUPLE:'+','.join(map(str,t))).encode()).hexdigest()[:8],16)%100
def dataset():
    tuples=list(itertools.product(range(8),range(8),range(8),range(3)))
    bins=[[t for t in tuples if p(bin_id(t))] for p in (lambda h:h<70,lambda h:70<=h<85,lambda h:h>=85)]
    rng=np.random.default_rng(DS_SEED)
    train=[(x,'i',a,b,0,k) for x in OPS for a,b,k in itertools.product(range(8),range(8),range(3))]
    val=[];test=[];ood=[]
    for x,y in itertools.product(OPS,OPS):
        if (x,y) in UNSEEN:
            ood.extend((x,y,*t) for t in bins[2]);continue
        for dest,bn,cap in zip((train,val,test),bins,(256,96,96)):
            dest.extend((x,y,*bn[i]) for i in rng.choice(len(bn),min(cap,len(bn)),replace=False))
    splits=(train,val,test,ood)
    for i,a in enumerate(splits):
        assert len(a)==len(set(a))
        for b in splits[i+1:]:assert not set(a)&set(b)
    composite_tuples={tuple(r[2:]) for r in train if r[1]!='i'}
    assert not composite_tuples&{tuple(r[2:]) for r in val+test+ood}
    assert not {(r[0],r[1]) for r in train}&UNSEEN
    assert {(r[0],r[1]) for r in ood}==UNSEEN
    return splits
def arrays(rows):
    x=np.array([[ALPHABET.index(c) for c in prompt(r)] for r in rows],np.int64)
    assert x.shape==(len(rows),T)
    y=np.zeros_like(x);m=np.zeros_like(x,dtype=bool);m[:,-1]=True
    for i,r in enumerate(rows):
        a=answer(r);assert a==independent_parser(prompt(r));y[i,-1]=1+a
    return x,y,m
def metrics(logits,rows,labels):
    logits=np.asarray(logits,float);labels=np.asarray(labels,int)
    z=logits-logits.max(axis=1,keepdims=True)
    nll=float(np.mean(np.log(np.exp(z).sum(axis=1))-z[np.arange(len(z)),labels]))
    pred=logits.argmax(1);hit=pred==labels
    families=sorted(set(r[:2] for r in rows))
    fam={a+b:float(hit[np.array([r[:2]==(a,b) for r in rows])].mean()) for a,b in families}
    bal=np.mean([hit[labels==1].mean(),hit[labels==2].mean()])
    return dict(nll=nll,perplexity=float(np.exp(nll)),accuracy=float(hit.mean()),balanced_accuracy=float(bal),macro_family_accuracy=float(np.mean(list(fam.values()))),families=fam,targets=len(rows))
def eval_model(m,ds,rows):
    z=np.concatenate([m.forward(ds[0][i:i+BATCH])[:,-1] for i in range(0,len(rows),BATCH)])
    return metrics(z,rows,ds[1][:,-1]),z
def labels_logits(p):
    z=np.full((len(p),27),-60.);z[:,1]=np.log(np.clip(p[:,0],1e-12,1));z[:,2]=np.log(np.clip(p[:,1],1e-12,1));return z
def symbolic_controls(raw,ds):
    # Recover complete atomic operation tables solely from primitive training examples.
    bits={}
    for row,y in zip(raw[0],ds[0][1][:,-1]):
        x,o,a,b,c,k=row
        if o=='i':bits[x,a,b,k]=int(y)-1
    assert len(bits)==len(OPS)*8*8*3
    table={(x,a,b):sum(bits[x,a,b,k]<<(2-k) for k in range(3)) for x in OPS for a in range(8) for b in range(8)}
    p0=float(np.mean(ds[0][1][:,-1]==1))
    result={}
    for key,rows,d in zip(('validation','test','ood'),raw[1:],ds[1:]):
        p=np.tile([p0,1-p0],(len(rows),1));pred=np.array([(table[y,table[x,a,b],c]>>(2-k))&1 for x,y,a,b,c,k in rows])
        q=np.full((len(rows),2),1e-12);q[np.arange(len(rows)),pred]=1-1e-12
        result[key]={'majority':metrics(labels_logits(p),rows,d[1][:,-1]),'primitive_table':metrics(labels_logits(q),rows,d[1][:,-1])}
    from sklearn.ensemble import ExtraTreesClassifier
    tr=time.perf_counter();model=ExtraTreesClassifier(n_estimators=64,random_state=37019,n_jobs=1).fit(ds[0][0],ds[0][1][:,-1]-1);elapsed=time.perf_counter()-tr
    for key,rows,d in zip(('validation','test','ood'),raw[1:],ds[1:]):result[key]['extra_trees']=metrics(labels_logits(model.predict_proba(d[0])),rows,d[1][:,-1])
    return dict(primitive_table_entries=len(table),extra_trees_seconds=elapsed,results=result)
def split_engine(engine):
    assert isinstance(engine,AugmentedPhaseFeatures)
    return SplitChartFeatures(engine.base,engine.residual)
def from_archived(panel,arm):
    folder=panel['folder'];root=ROOT/'benchmarks/coherent_residual_r33/checkpoints'
    if arm=='gelu-matched':
        path=root/'warm'/f'{folder}-gelu-warm-expanded.npz'
        w=dict(np.load(path,allow_pickle=False));rng=np.random.default_rng(panel['seed']+37037)
        extra=round((17355-sum(v.size for v in w.values()))/65)
        if extra>0:
            w['block2.ffn.0.weight']=np.concatenate((w['block2.ffn.0.weight'],rng.uniform(-1/math.sqrt(32),1/math.sqrt(32),(extra,32))),axis=0)
            w['block2.ffn.0.bias']=np.concatenate((w['block2.ffn.0.bias'],np.zeros(extra)))
            w['block2.ffn.2.weight']=np.concatenate((w['block2.ffn.2.weight'],np.zeros((32,extra))),axis=1)
        return AnalyticTransformer(w),path,{},AnalyticTransformer(dict(np.load(path,allow_pickle=False)))
    kind=arm.split('-')[0];row=next(a for a in panel['arms'] if a['arm']==kind);path=root/'adaptive'/f'{folder}-{kind}.npz'
    assert sha(path)==row['weight_sha256'];w=dict(np.load(path,allow_pickle=False))
    engine=make_engine(kind,row['keys'],row['edges']);ref=AnalyticTransformer(w,engine)
    if arm.endswith('split'):
        w['block2.ffn.coherence']=initial_chart(w['block2.ffn.circuit.theta']);engine=split_engine(engine)
    return AnalyticTransformer(w,engine),path,dict(keys=row['keys'],edges=row['edges']),ref
def discover(w,ds,seed):
    # Training-only answer positions; no validation/heldout prompts/labels.
    tx,ty,tm=ds[0];rng=np.random.default_rng(seed+875)
    idx=rng.choice(len(tx),512,replace=False);m=FrozenCausalModel.__new__(FrozenCausalModel);m.w=w;e=base_engine();xs=[];zs=[]
    for i in range(0,len(idx),32):
        x,z=frozen_trunk(m,tx[idx[i:i+32]]);xs.append(x[:,-1]);zs.append(z[:,-1])
    x,z=np.concatenate(xs),np.concatenate(zs)
    h=np.tanh(z@w['block2.ffn.input.weight'].T+w['block2.ffn.input.bias']);theta=w['block2.ffn.circuit.theta'];B=e.features(h,theta);r=x+B@w['block2.ffn.output.weight'].T+w['block2.ffn.output.bias']
    std=np.sqrt(r.var(1,keepdims=True)+1e-5);nh=(r-r.mean(1,keepdims=True))/std
    logits=(nh*w['norm.weight']+w['norm.bias'])@w['head.weight'].T+w['head.bias'];pr=np.exp(logits-logits.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True);y=ty[idx,-1];pr[np.arange(len(y)),y]-=1
    d=(pr@w['head.weight'])*w['norm.weight'];G=-(d-d.mean(1,keepdims=True)-nh*(d*nh).mean(1,keepdims=True))/std
    train=np.arange(384);hold=np.arange(384,len(h));q,c,ce=dictionary();choices={k:[] for k in ('quantum','classical','product')}
    for edges in GRAPHS:
        a=angles(h,theta,edges)
        for mode,keys in [('quantum',q),('classical',ce),('product',q)]:
            F=evaluate_dict(a,keys,edges,'entangled' if mode=='quantum' else mode)
            sel,score=omp_select(F,B,G,train,hold,k=23)
            choices[mode].append(dict(edges=edges,keys=[keys[i] for i in sel],train_fold_score=score,pool_size=len(keys)))
    best={k:max(v,key=lambda x:x['train_fold_score']) for k,v in choices.items()}
    return best,dict(search=choices,fit_rows=384,internal_hold_rows=128,indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest())
def from_common(panel,arm,discovery):
    path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{panel["folder"]}-wide-phase.npz'
    w=dict(np.load(path,allow_pickle=False));kind=arm.split('-')[1];d=discovery[kind]
    ref=AnalyticTransformer(w,base_engine());engine=make_engine(kind,d['keys'],d['edges'])
    w['block2.ffn.output.weight']=np.concatenate((w['block2.ffn.output.weight'],np.zeros((32,23))),axis=1)
    w['block2.ffn.coherence']=initial_chart(w['block2.ffn.circuit.theta'])
    return AnalyticTransformer(w,split_engine(engine)),path,d,ref
def train(panel,arm,raw,ds,idx,out,discovery=None):
    if arm.startswith('common-'):m,path,config,ref=from_common(panel,arm,discovery)
    else:m,path,config,ref=from_archived(panel,arm)
    err=float(np.max(abs(m.forward(ds[1][0][:16])-ref.forward(ds[1][0][:16]))));assert err<1e-10
    init,_=eval_model(m,ds[1],raw[1]);hist=[dict(step=0,validation=init)];best=(init['nll'],0,{k:v.copy() for k,v in m.w.items()});opt=AdamW(m.w);elapsed=0
    tx,ty,tm=ds[0]
    for step,ids in enumerate(idx,1):
        t=time.perf_counter();loss,g=m.loss_grad(tx[ids],ty[ids],tm[ids]);opt.update(m.w,g,.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/STEPS))/2));elapsed+=time.perf_counter()-t
        if step%200==0:
            val,_=eval_model(m,ds[1],raw[1]);hist.append(dict(step=step,validation=val))
            if val['nll']<best[0]:best=(val['nll'],step,{k:v.copy() for k,v in m.w.items()})
            if step%600==0:print('step',panel['folder'],arm,step,round(val['accuracy'],4),round(elapsed,2),flush=True)
    m.w=best[2];results={};logits=None
    for name,d,r in zip(('validation','test','ood'),ds[1:],raw[1:]):
        results[name],logits=eval_model(m,d,r)
    save=out/f'{panel["folder"]}-{arm}.npz';np.savez_compressed(save,**m.w)
    if arm.startswith('common-'):clone=from_common(panel,arm,discovery)[0]
    else:clone=from_archived(panel,arm)[0]
    clone.w=dict(np.load(save,allow_pickle=False));replay=float(np.max(abs(clone.forward(ds[3][0][:16])-m.forward(ds[3][0][:16]))));assert replay<1e-12
    res=dict(arm=arm,params=sum(v.size for v in m.w.values()),updates=STEPS,target_presentations=STEPS*BATCH,best_step=best[1],training_seconds=elapsed,initial_logit_error=err,weight_sha256=sha(save),weights_file=save.name,source_sha256=sha(path),source_path=str(path.relative_to(ROOT)),config=config,history=hist,reload_logit_error=replay,**results)
    print('RESULT',panel['folder'],arm,results['test']['accuracy'],results['ood']['accuracy'],results['ood']['macro_family_accuracy'],elapsed,flush=True)
    return res
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--panels',default='0,1');p.add_argument('--arms',default='quantum-split,quantum-tied,classical-split,product-split,gelu-matched,common-quantum-split,common-classical-split,common-product-split');args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);raw=dataset();ds=[arrays(q) for q in raw]
    controls=symbolic_controls(raw,ds)
    plan=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    receipt=dict(scope='synthetic primitive composition, no tools in neural inference; all answer-only matched updates',splits=list(map(len,raw)),split_sha256=hashlib.sha256(json.dumps(raw).encode()).hexdigest(),heldout_pairs=sorted(UNSEEN),controls=controls,rows=[])
    print('dataset',receipt['splits'],receipt['split_sha256'],flush=True)
    for k in map(int,args.panels.split(',')):
        panel=plan['rows'][k];folder=panel['folder'];seed=37060+k;rng=np.random.default_rng(seed);idx=[];buf=np.empty(0,int)
        for step in range(STEPS):
            if len(buf)<BATCH:buf=np.concatenate((buf,rng.permutation(len(raw[0]))))
            idx.append(buf[:BATCH].copy());buf=buf[BATCH:]
        row=dict(folder=folder,seed=seed,arms=[],index_sha256=hashlib.sha256(np.array(idx).tobytes()).hexdigest());receipt['rows'].append(row)
        for arm in args.arms.split(','):
            if arm.startswith('common-') and 'discovery' not in row:
                t=time.perf_counter();w=dict(np.load(ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz',allow_pickle=False));d,e=discover(w,ds,seed);row.update(discovery=d,discovery_evidence=e,discovery_seconds=time.perf_counter()-t)
            row['arms'].append(train(panel,arm,raw,ds,idx,args.out,row.get('discovery')))
            (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
