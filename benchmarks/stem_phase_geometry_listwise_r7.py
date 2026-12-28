"""Listwise proof-cost learning with same-budget fused relational geometry.

The complete candidate set is supervised, not isolated pair labels. Retain
old structural coordinates and append the new chart signature, reducing
the hidden width to keep parameter budgets comparable.
"""
import argparse,functools,gzip,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import stem_phase_geometry_r7 as r
from axiom_gtc.continuum_phase_torch import TorchContinuumCircuit
from axiom_gtc.continuum_phase_features import OBS,WIDE_OBS
from axiom_gtc.continuum_phase_dag import PhaseProductDAG

MODES=('base-list-ry','fusion-list-classical','fusion-list-trig','fusion-list-ry','fusion-list-phase','fusion-list-wide')
SEEDS=r.SEEDS

class ListRanker(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode;self.geometry=mode.startswith('fusion')
        d,h=(85,23) if self.geometry else (59,32)
        self.body=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,8),nn.Tanh())
        kind=mode.split('-')[-1]
        if kind=='classical':
            self.quantum=nn.Sequential(nn.Linear(8,4),nn.GELU());self.head=nn.Linear(4,1)
        else:
            q={'phase':'phase','wide':'wide-phase','ry':'ry','trig':'classical-trig'}[kind]
            self.quantum=TorchContinuumCircuit(q,library=r.LIB,observables=WIDE_OBS if kind=='wide' else OBS)
            if kind in ('phase','wide'):self.quantum.engine.plan=PhaseProductDAG(self.quantum.engine.plan,r.LIB)
            self.head=nn.Linear(23,1)
    def forward(self,x):return self.head(self.quantum(self.body(x))).squeeze(-1)


def pack(groups,fusion):
    m=max(map(len,groups));n=len(groups);d=85 if fusion else 59
    x=np.zeros((n,m,d),np.float32);cost=np.zeros((n,m),np.float32);mask=np.zeros((n,m),bool)
    for i,group in enumerate(groups):
        for j,(base,geom,k) in enumerate(group):
            x[i,j]=tuple(base)+tuple(geom[33:]) if fusion else base
            cost[i,j]=math.log1p(k);mask[i,j]=True
    return tuple(torch.from_numpy(a) for a in (x,cost,mask))


def scores(model,x,mask):
    # Compute only legal alternatives; padding never enters the model.
    s=torch.zeros(mask.shape,dtype=x.dtype)
    v=x[mask]
    s[mask]=torch.cat([model(v[i:i+1024]) for i in range(0,len(v),1024)])
    return s.masked_fill(~mask,-1e9)


def loss(model,x,cost,mask):
    s=scores(model,x,mask)
    minimum=cost.masked_fill(~mask,1e9).min(1).values
    regret=(cost-minimum[:,None]).clamp_min(0)*mask
    # Soft teacher prioritizes the least costly successful action; the
    # expected-regret penalty directly discourages high-cost alternatives.
    teacher=torch.softmax((-regret/.5).masked_fill(~mask,-1e9),1)
    logp=torch.log_softmax(s,1);p=logp.exp()
    return -(teacher*logp).sum(1).mean()+.5*(p*regret).sum(1).mean()+.1*F.smooth_l1_loss(s[mask],-cost[mask])

@torch.no_grad()
def metrics(model,data):
    model.eval();xs,cs,ms=data
    regret=[];top=pair_correct=pair_n=0
    for i in range(0,len(xs),32):
        x,c,m=xs[i:i+32],cs[i:i+32],ms[i:i+32]
        s=scores(model,x,m);best=c.masked_fill(~m,1e9).min(1).values
        selected=c.gather(1,s.argmax(1,keepdim=True)).ravel()
        regret.extend((selected-best).tolist());top+=int((selected==best).sum())
        a=c[:,:,None];b=c[:,None,:];sa=s[:,:,None];sb=s[:,None,:]
        p=(a<b)&m[:,:,None]&m[:,None,:]
        pair_n+=int(p.sum());pair_correct+=int(((sa>sb)&p).sum())
    return dict(top_action_accuracy=top/len(xs),mean_log_regret=float(np.mean(regret)),pair_accuracy=pair_correct/pair_n,groups=len(xs),pairs=pair_n)

def fit(mode,seed,train,val,epochs,out):
    torch.manual_seed(seed);model=ListRanker(mode);opt=torch.optim.AdamW(model.parameters(),lr=.002)
    x,c,m=train[model.geometry];valid=val[model.geometry];rng=torch.Generator().manual_seed(seed+1)
    history=[];best=None;elapsed=0.;steps=0
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(x),generator=rng).split(48):
            begin=time.perf_counter();opt.zero_grad(set_to_none=True)
            L=loss(model,x[ids],c[ids],m[ids]);L.backward();opt.step();elapsed+=time.perf_counter()-begin;steps+=1
        z=metrics(model,valid);history.append(dict(epoch=epoch,steps=steps,train_seconds=elapsed,**z))
        key=(z['mean_log_regret'],-z['top_action_accuracy'],-z['pair_accuracy'])
        if best is None or key<best[0]:best=(key,epoch,{k:v.detach().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]);model.eval();name=f'{mode}-{seed}.npz'
    np.savez_compressed(out/name,**{k:v.numpy() for k,v in best[2].items()})
    result=dict(mode=mode,seed=seed,params=sum(v.numel() for v in model.parameters()),best_epoch=best[1],
       history=history,validation=metrics(model,valid),weights_file=name,weight_sha256=r.sha(out/name),train_seconds=elapsed)
    print(mode,seed,result['validation'],'sec',round(elapsed,2),flush=True)
    return model,result

def rank_factory(model,priority=False):
    cache={};stats=dict(scores=0,calls=0)
    @torch.no_grad()
    def rank(ctx,g,aa):
        import itertools
        aa=sorted(aa,key=r.c.tier)
        for tier,grp in itertools.groupby(aa,key=r.c.tier):
            group=tuple(grp)
            if tier==0 or len(group)==1:yield from group;continue
            key=(ctx,g,group)
            if key not in cache:
                x=[]
                for a in group:
                    b=r.features(ctx,g,a)
                    x.append(b+r.features(ctx,g,a,True)[33:] if model.geometry else b)
                s=model(torch.tensor(x,dtype=torch.float32)).tolist();stats['calls']+=1;stats['scores']+=len(s)
                def k(i):
                    if not priority:return (0,-s[i])
                    ch=r.c.children(ctx,g,group[i]);verified=all(r.obligation_chart(cx,gx).lookup(gx) is not None for cx,gx in ch)
                    return (int(not verified),-s[i])
                cache[key]=tuple(group[i] for i in sorted(range(len(group)),key=k))
            yield from cache[key]
    return rank,stats

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pairwise',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--epochs',type=int,default=40);args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);args.out.mkdir(parents=True,exist_ok=True)
    parts=r.t.dataset();known,counts=r.all_known(parts)
    aug,known=r.certified_family_panel(r.stress.templates,known,729201,15,max_tokens=72)
    va,known=r.certified_family_panel(r.stress.templates,known,729202,5,max_tokens=72)
    tr,seen,trainmeta=r.make_labeled(parts['train']+r.augmentation(aug))
    val,_,valmeta=r.make_labeled(parts['validation']+r.augmentation(va),seen)
    prior=json.loads((args.pairwise/'prior-overlap-audit.json').read_text())
    panel=args.pairwise/'sealed-panel.json.gz'
    test=[{**x,'formula':r.ind.tuple_tree(x['formula'])} for x in json.loads(gzip.decompress(panel.read_bytes())) if x['id'] not in prior['excluded_ids']]
    assert len(test)==237
    train={fusion:pack(tr,fusion) for fusion in (False,True)};valid={fusion:pack(val,fusion) for fusion in (False,True)}
    # Information-preservation audit for fused coordinates.
    alias={'base':0,'geometry':0,'fusion':0}
    for group in tr:
        for a,b in __import__('itertools').combinations(group,2):
            if a[2]==b[2]:continue
            alias['base']+=a[0]==b[0];alias['geometry']+=a[1]==b[1]
            alias['fusion']+=a[0]==b[0] and a[1][33:]==b[1][33:]
    result=dict(scope='Same sealed alpha-clean roots, matched listwise objective and proof engine; weights selected using validation top-action regret',
        panel_sha256=r.sha(panel),excluded_ids=prior['excluded_ids'],train=trainmeta,validation=valmeta,
        conflicting_feature_pairs=alias,training=[],results={})
    print('FUSION ALIAS',alias,flush=True)
    models={}
    for seed in SEEDS:
        for mode in MODES:
            m,z=fit(mode,seed,train,valid,args.epochs,args.out);models[(mode,seed)]=m;result['training'].append(z)
    def select(modes):
        z=min((x for x in result['training'] if x['mode'] in modes),key=lambda x:(x['validation']['mean_log_regret'],-x['validation']['top_action_accuracy']))
        return z['mode'],z['seed']
    phase=select(('fusion-list-phase','fusion-list-wide'));classic=select(('fusion-list-classical','fusion-list-trig'))
    result['selected']=dict(phase=phase,classical=classic)
    factories={f'{mode}-{seed}':lambda m=m:rank_factory(m) for (mode,seed),m in models.items()}
    factories['selected-phase-cert-priority']=lambda:rank_factory(models[phase],True)
    factories['selected-classical-cert-priority']=lambda:rank_factory(models[classic],True)
    factories['chart-shortcut-phase']=lambda:rank_factory(models[phase],True)
    factories['chart-shortcut-classical']=lambda:rank_factory(models[classic],True)
    proofs={}
    for cap in r.CAPS:
        result['results'][str(cap)]={}
        for name,f in factories.items():
            terms=[];z=r.run_rows(test,f,cap,shortcut=name.startswith('chart-shortcut'),proofs=terms if cap==128 else None)
            result['results'][str(cap)][name]=z
            if cap==128:proofs[name]={'heldout':terms}
            print(cap,name,z['proved'],z['positive_nodes'],round(z['seconds'],3),flush=True)
        (args.out/'research-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    result['lean_exported']=r.t.export_lean(proofs,args.out/'proofs.lean')
    (args.out/'research-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
