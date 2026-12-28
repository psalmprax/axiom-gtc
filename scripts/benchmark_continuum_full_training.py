"""Train all parameters of actual character Transformers, matched schedule.

A candidate observable dictionary is selected only on a fixed training
subset. Validation selects checkpoints; test labels are never used to fit.
"""
import argparse,json,math,statistics,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from axiom_gtc.continuum_phase_features import PhasePolynomial,ContinuumPhaseFeatures,MASKS,OBS,WIDE_OBS
from axiom_gtc.continuum_causal_head import frozen_trunk,init_head
from axiom_gtc.continuum_phase_torch import full_model
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from benchmark_r4_hybrid_lifetime import data,blocks,sha

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'
ARMS=('phase','phase-selected','product-selected','classical-trig','ry','gelu','ry-warm','gelu-warm')
PANELS=(('qtransformer-checkpoints',693201),('qtransformer-sparse-second',693202))


def get_pool(seed):
    rng=np.random.default_rng(seed)
    pool=list(OBS);seen=set(pool)
    # Choose feasible mixed Pauli characters by subset sums of the active
    # phase masks. Exact algebra excludes impossible/identically zero rows.
    for x in rng.permutation(np.arange(1,256)):
        x=int(x)
        if x.bit_count()>4:continue
        active=[m for m in MASKS if (m&x).bit_count()%2]
        zs={0}
        for m in active:zs|={v^m for v in zs}
        zchoices=sorted(zs,key=lambda z:(z.bit_count(),z))
        union=list(zchoices[:3])+[int(v) for v in rng.choice(zchoices,min(3,len(zchoices)),replace=False)]
        for z in union:
            if (x,z) not in seen:
                pool.append((x,z));seen.add((x,z))
                if len(pool)==256:return tuple(pool)
    return tuple(pool)


def discover(checkpoint,train,seed):
    start=time.perf_counter()
    model=FrozenCausalModel(checkpoint,'compiled-native')
    rng=np.random.default_rng(seed+875)
    tok,y,mask=blocks(train)
    rows=rng.choice(len(tok)-1,192,replace=False)
    xs=[];zs=[]
    for i in range(0,len(rows),32):
        x,z=frozen_trunk(model,tok[rows[i:i+32]]);xs.append(x);zs.append(z)
    x,z=np.concatenate(xs).reshape(-1,32),np.concatenate(zs).reshape(-1,32)
    y=y[rows].ravel()
    # Negative loss gradient in residual coordinates at the unchanged trunk.
    h=(x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)
    logits=(h*model.w['norm.weight']+model.w['norm.bias'])@model.w['head.weight'].T+model.w['head.bias']
    p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    p[np.arange(len(y)),y]-=1
    d=(p@model.w['head.weight'])*model.w['norm.weight']
    target=-(d-d.mean(1,keepdims=True)-h*(d*h).mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)
    target-=target.mean(0)
    w=init_head('phase',seed);u=np.tanh(z@w['wi'].T+w['bi'])
    a=np.concatenate([ContinuumPhaseFeatures().angles(u[i:i+1024],w['theta']) for i in range(0,len(u),1024)])
    pool=get_pool(seed);values=[]
    for i in range(0,len(pool),32):
        plan=PhasePolynomial(observables=pool[i:i+32])
        values.append(np.concatenate([plan.evaluate(a[j:j+1024]) for j in range(0,len(a),1024)]))
    features=np.concatenate(values,axis=1);features-=features.mean(0)
    selected=[]
    # Orthogonal multi-target matching pursuit in the training tangent
    # space, no validation/test labels and identical 23 output slots.
    for _ in range(23):
        norms=np.linalg.norm(features,axis=0);scores=np.sum((features.T@target)**2,axis=1)/np.maximum(norms**2,1e-20)
        scores[norms<1e-9]=-1
        if selected:scores[selected]=-1
        j=int(np.argmax(scores))
        if scores[j]<0:raise ValueError('insufficient independent observables')
        selected.append(j);q=features[:,j]/norms[j]
        features-=q[:,None]*(q@features)[None,:]
        target-=q[:,None]*(q@target)[None,:]
    obs=tuple(pool[j] for j in selected);plan=PhasePolynomial(observables=obs)
    return obs,dict(pool_size=len(pool),training_only_targets=len(x),selected_observables=obs,
        interference_observables=sum(n>0 for n in plan.nullities),nodes=len(plan.nodes),terms=len(plan.terms),
        seconds=time.perf_counter()-start)


def tensors(part):
    x,y,m=blocks(part)
    return torch.from_numpy(x).long(),torch.from_numpy(y).long(),torch.from_numpy(m)


def evaluate(model,d):
    x,y,m=d;loss=correct=count=0
    start=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(x),32):
            rows=slice(i,i+32);l=model(x[rows]);valid=m[rows]
            log=l[valid];target=y[rows][valid]
            loss+=float(nn.functional.cross_entropy(log,target,reduction='sum'))
            correct+=int((log.argmax(1)==target).sum());count+=len(target)
    return dict(nll=loss/count,perplexity=math.exp(loss/count),accuracy=correct/count,
                targets=count,seconds=time.perf_counter()-start)


def incoming(path):
    with np.load(path,allow_pickle=False) as a:
        return {k:torch.from_numpy(a[k].astype(np.float32,copy=True)) for k in a.files}


def initialize(arm,source,classical,seed,selected):
    mode={'ry-warm':'ry','gelu-warm':'gelu'}.get(arm,arm)
    obs=selected if arm in ('phase-selected','product-selected') else WIDE_OBS if arm=='wide-phase' else OBS
    torch.manual_seed(seed)
    model=full_model(mode,library=LIB,observables=obs)
    prior=incoming(classical if arm=='gelu-warm' else source)
    if arm=='gelu-warm' and prior['block2.ffn.0.weight'].shape[0]!=16:
        h=prior['block2.ffn.0.weight'].shape[0]
        model.block2.ffn=nn.Sequential(nn.Linear(32,h),nn.GELU(),nn.Linear(h,32))
    if arm in ('ry-warm','gelu-warm'):
        model.load_state_dict(prior,strict=True)
    else:
        common={k:v for k,v in prior.items() if not k.startswith('block2.ffn.')}
        missing,unexpected=model.load_state_dict(common,strict=False)
        assert not unexpected and all(k.startswith('block2.ffn.') for k in missing)
        # Exactly same reset head weights for all 23-feature arms. Classical
        # GELU receives its own corresponding initialization and 24 more parameters.
        weights=init_head('gelu' if mode=='gelu' else 'phase',seed)
        with torch.no_grad():
            if mode=='gelu':
                for p,k in ((model.block2.ffn[0].weight,'wi'),(model.block2.ffn[0].bias,'bi'),
                            (model.block2.ffn[2].weight,'wo'),(model.block2.ffn[2].bias,'bo')):
                    p.copy_(torch.from_numpy(weights[k]))
            else:
                f=model.block2.ffn
                for p,k in ((f.input.weight,'wi'),(f.input.bias,'bi'),(f.circuit.theta,'theta'),
                            (f.output.weight,'wo'),(f.output.bias,'bo')):
                    p.copy_(torch.from_numpy(weights[k]))
    return mode,obs,model


def train(arm,source,classical,seed,selected,datasets,indices,steps,out,use_dag=False):
    mode,obs,model=initialize(arm,source,classical,seed,selected)
    if use_dag:
        if mode not in ('phase','phase-selected','product-selected','wide-phase'):
            raise ValueError("DAG benchmark requires a phase model")
        engine=model.block2.ffn.circuit.engine
        engine.plan=PhaseProductDAG(engine.plan,LIB)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    x,y,m=datasets[0]
    history=[dict(update=0,train_seconds=0,validation=evaluate(model,datasets[1]))]
    best=(history[0]['validation']['nll'],0,{k:v.detach().clone() for k,v in model.state_dict().items()})
    train_seconds=0.;recent=[]
    for step,idx in enumerate(indices,1):
        tic=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        l=model(x[idx]);loss=nn.functional.cross_entropy(l[m[idx]],y[idx][m[idx]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        lr=.002*(.25+.75*(1+math.cos(math.pi*(step-1)/steps))/2)
        for group in opt.param_groups:group['lr']=lr
        opt.step();train_seconds+=time.perf_counter()-tic;recent.append(float(loss.detach()))
        if step%100==0 or step==steps:
            val=evaluate(model,datasets[1])
            history.append(dict(update=step,train_seconds=train_seconds,mean_train_nll=float(np.mean(recent[-100:])),validation=val))
            if val['nll']<best[0]:best=(val['nll'],step,{k:v.detach().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]);test=evaluate(model,datasets[2]);val=evaluate(model,datasets[1])
    path=out
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    check=full_model(mode,library=LIB,observables=obs)
    if use_dag:
        engine=check.block2.ffn.circuit.engine
        engine.plan=PhaseProductDAG(engine.plan,LIB)
    if arm=='gelu-warm' and model.block2.ffn[0].out_features!=16:
        h=model.block2.ffn[0].out_features;check.block2.ffn=nn.Sequential(nn.Linear(32,h),nn.GELU(),nn.Linear(h,32))
    check.load_state_dict(incoming(path))
    with torch.no_grad():
        replay=float((check(datasets[2][0][:16])-model(datasets[2][0][:16])).abs().max())
    assert replay==0
    print(arm,'val',round(val['perplexity'],5),'test',round(test['perplexity'],5),'best',best[1],'sec',round(train_seconds,3),flush=True)
    return dict(arm=arm,mode=mode,params=sum(p.numel() for p in model.parameters()),best_update=best[1],
        train_seconds=train_seconds,validation=val,test=test,history=history,weight_sha256=sha(path),
        weights_file=path.name,reload_logit_error=replay,observables=obs if mode!='gelu' else None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=600)
    p.add_argument('--panels',type=int,default=2);p.add_argument('--batch',type=int,default=16);p.add_argument('--arms',default=','.join(ARMS));p.add_argument('--dag',action='store_true')
    args=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.set_grad_enabled(True)
    parts,bounds=data();ds=[tensors(part) for part in parts];out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for folder,seed in PANELS[:args.panels]:
        print('PANEL',folder,flush=True)
        p=ROOT/'benchmarks/data'/folder;source=next(p.glob('hybrid-matched-*.npz'));classical=next(p.glob('classical-matched-*.npz'))
        selected,discovery=discover(source,parts[0],seed);print('geometry',discovery,flush=True)
        rng=np.random.default_rng(seed+100);indices=[];buf=np.empty(0,dtype=int);n=len(ds[0][0])-1
        for step in range(args.steps):
            if len(buf)<args.batch:buf=np.concatenate((buf,rng.permutation(n)))
            indices.append(torch.from_numpy(buf[:args.batch].copy()).long());buf=buf[args.batch:]
        results=[]
        for arm in args.arms.split(','):
            if folder=='qtransformer-sparse-second' and arm=='ry-warm':continue
            results.append(train(arm,source,classical,seed,selected,ds,indices,args.steps,out/f'{folder}-{arm}.npz',use_dag=args.dag))
        rows.append(dict(folder=folder,seed=seed,source_sha256=sha(source),classical_sha256=sha(classical),
            discovery=discovery,arms=results,presented_targets=args.steps*args.batch*24))
        (out/'full-training-receipt.json').write_text(json.dumps(dict(torch=torch.__version__,steps=args.steps,batch=args.batch,shared_product_dag=args.dag,
            splits=bounds,selection='training subset for geometry; lowest validation NLL checkpoint; test never fits weights',
            rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
