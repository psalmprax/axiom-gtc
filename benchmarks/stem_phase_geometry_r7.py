"""Fresh independently certified proof families and matched phase rankers.

Train only on historical training roots plus separate constructive families.
Never expose test witnesses/labels to ranking. Use exact same rollout and
candidate feature budget across learned arms; report symbolic controls.
"""
from pathlib import Path
import argparse,functools,gzip,hashlib,itertools,json,math,random,statistics,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import stem_theorem_search as t
import stem_theorem_profiles as old
import stem_cost_ranker as c
import stem_independent_panel as ind
import stem_integrated_proof_benchmark as integrated
import stem_structural_stress as stress
import stem_fast_proof_execution as fast
from axiom_gtc.proof_obligation_geometry import obligation_chart,candidate_geometry
from axiom_gtc.continuum_phase_torch import TorchContinuumCircuit
from axiom_gtc.continuum_phase_features import OBS,WIDE_OBS
from axiom_gtc.continuum_phase_dag import PhaseProductDAG

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'
I,A,O=t.I,t.A,t.O
H,L,App,Pair,Case,Fst,Snd,bind=stress.H,stress.L,stress.App,stress.Pair,stress.Case,stress.Fst,stress.Snd,stress.bind
SEEDS=(729101,729102)
ARMS=('base-ry','base-classical','geom-ry','geom-classical','geom-trig','geom-phase','geom-product','geom-wide')
CAPS=(16,32,64,128)

def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def new_templates(a,b,c,d):
    # Distinct proof skeletons, constructed before solving. Compound atom
    # substitutions and irrelevant premises vary the dependency graph.
    return {
        'nested_bridge':bind([A(I(a,b),A(I(b,c),I(c,d))),a,I(b,d),I(d,a)],
            App(Snd(Snd(H(0))),App(Fst(Snd(H(0))),App(Fst(H(0)),H(1))))),
        'higher_order_bridge':bind([I(I(a,b),c),I(a,d),I(d,b),I(c,d)],
            App(H(0),L(a,App(H(2),App(H(1),H(4)))))),
        'branch_convergence':bind([O(a,b),I(a,c),I(b,d),I(c,d),I(d,c)],
            Case(H(0),App(H(3),App(H(1),H(5))),App(H(2),H(5)))),
        'disjunctive_projection':bind([A(I(a,c),I(b,d)),O(a,b),I(d,a)],
            Case(H(1),('inl',App(Fst(H(0)),H(3)),d),('inr',c,App(Snd(H(0)),H(3))))),
        'paired_shared_result':bind([I(a,O(b,c)),a,I(b,d),I(c,d),I(d,b)],
            Pair(Case(App(H(0),H(1)),App(H(2),H(5)),App(H(3),H(5))),App(H(0),H(1)))),
        'conditional_absurdity':bind([I(a,b),I(b,t.FALSE),O(a,c),I(d,b)],
            Case(H(2),('absurd',c,App(H(1),App(H(0),H(4)))),H(4))),
        'crossed_implications':bind([I(a,b),I(c,d),I(b,c),I(d,a),A(a,d)],
            Pair(App(H(1),App(H(2),App(H(0),Fst(H(4))))),App(H(2),App(H(0),App(H(3),Snd(H(4))))))),
        'higher_order_pair':bind([I(a,b),I(b,c),I(I(a,c),d),I(d,b)],
            Pair(App(H(2),L(a,App(H(1),App(H(0),H(4))))),App(H(3),App(H(2),L(a,App(H(1),App(H(0),H(4)))))))),
    }

def all_known(parts):
    roots=[r[0] for k in ('train','validation','test') for r in parts[k]]+parts['negative']
    data=ROOT/'benchmarks/data'
    source_counts={}
    for path in sorted(data.glob('stem-*panel*')):
        if path.suffix not in ('.json','.gz'):continue
        raw=path.read_bytes()
        if path.suffix=='.gz':raw=gzip.decompress(raw)
        rows=json.loads(raw);rows=rows.get('rows',[]) if isinstance(rows,dict) else rows
        found=[]
        for r in rows:
            if isinstance(r,dict) and 'formula' in r:found.append(ind.tuple_tree(r['formula']))
        roots+=found;source_counts[path.name]=len(found)
    return {c.canonical_state((),f) for f in roots},source_counts

def atom(rng,depth):
    if depth==0 or rng.random()<.48:return rng.choice(t.ATOMS)
    return rng.choice((I,A,O))(atom(rng,depth-1),atom(rng,depth-1))

def certified_family_panel(templates,known,seed,n_per_family,depths=(1,2),max_tokens=114):
    rng=random.Random(seed);seen=set(known);rows=[];counts={}
    family_names=list(templates(*t.ATOMS))
    for depth in depths:
        for _ in range(50000):
            for family,p in templates(*(atom(rng,depth) for _ in range(4))).items():
                key=(family,depth)
                if counts.get(key,0)>=n_per_family:continue
                g=ind.infer_index(p);size=len(t.formula_tokens(g))
                if not 18<=size<=max_tokens:continue
                sig=c.canonical_state((),g)
                if sig in seen:continue
                assert ind.check_proof(g,p)
                seen.add(sig);counts[key]=counts.get(key,0)+1
                rows.append(dict(id=f'{family}-{depth}-{counts[key]}',family=family,depth=depth,formula=g,
                    expected=True,certificate=p,tokens=size))
            if all(counts.get((f,depth),0)>=n_per_family for f in family_names):break
        else:raise ValueError('panel generation exhausted')
    rng.shuffle(rows)
    return rows,seen

def negatives(known,seed,per_type):
    rng=random.Random(seed);seen=set(known);out=[];counts={'classical_invalid':0,'constructive_invalid':0}
    for _ in range(20000):
        if all(v>=per_type for v in counts.values()):break
        a,b,d=atom(rng,2),atom(rng,2),atom(rng,1)
        g=rng.choice((I(I(I(a,t.FALSE),t.FALSE),a),I(I(I(a,b),a),a),
                      I(O(a,b),A(a,b)),I(I(a,b),I(b,a)),I(A(I(a,b),d),I(a,A(b,d)))))
        sig=c.canonical_state((),g)
        if sig in seen or len(t.formula_tokens(g))>114:continue
        kind='classical_invalid' if ind.classical_countermodel(g) is not None else 'constructive_invalid'
        if counts[kind]>=per_type:continue
        w,_=integrated.countermodel(g)
        if w is None or not ind.verify_model(g,w):continue
        seen.add(sig);counts[kind]+=1
        out.append(dict(id=f'{kind}-{counts[kind]}',family=kind,depth=2,formula=g,expected=False,countermodel=w,tokens=len(t.formula_tokens(g))))
    if any(v!=per_type for v in counts.values()):raise ValueError("negative generation exhausted")
    return out,seen

def augmentation(rows):
    out=[]
    for r in rows:
        goal=r['formula']
        p,tr,n=t.search(goal,2048,c.heuristic)
        if p is not None:
            assert ind.check_proof(goal,p)
            out.append((goal,r['family'],p,tr))
    return out

@functools.lru_cache(maxsize=32768)
def features(ctx,g,a,geometry=False):
    if not geometry:return tuple(c.features(ctx,g,a))
    base=features(ctx,g,a,False)
    return tuple(candidate_geometry(ctx,g,c.children(ctx,g,a),base[:33]))

def make_labeled(rows,excluded=()):
    seen=set(excluded);groups=[];count=0;success=0
    for goal,k,term,trace in rows:
        for ctx,g,_ in trace:
            key=c.canonical_state(ctx,g)
            if key in seen:continue
            seen.add(key);aa=t.actions(ctx,g)
            if len(aa)<2:continue
            group=[]
            for a in aa:
                proof,n=c.rollout(ctx,g,96,old.heuristic,a)
                if proof is not None:assert ind.infer_index(proof,ctx)==g
                cost=n if proof is not None else 384
                group.append((features(ctx,g,a),features(ctx,g,a,True),cost))
                count+=1;success+=proof is not None
            if len({r[2] for r in group})>1:groups.append(group)
    return groups,seen,dict(states=len(groups),candidate_rollouts=count,successes=success)

def pairs(groups):
    base=[];geom=[];hi=[];lo=[];tie={'base':0,'geometry':0}
    for group in groups:
        for a,b in itertools.combinations(group,2):
            if a[2]==b[2]:continue
            good,bad=(a,b) if a[2]<b[2] else (b,a)
            base.append((good[0],bad[0]));geom.append((good[1],bad[1]))
            hi.append(math.log1p(good[2]));lo.append(math.log1p(bad[2]))
            tie['base']+=good[0]==bad[0]
            tie['geometry']+=good[1]==bad[1]
    result={}
    for mode,x in [('base',base),('geometry',geom)]:
        a=np.array(x,np.float32)
        result[mode]=(torch.from_numpy(a[:,0].copy()),torch.from_numpy(a[:,1].copy()),
                      torch.tensor(hi,dtype=torch.float32),torch.tensor(lo,dtype=torch.float32))
    return result,dict(pairs=len(base),identical_conflicting_pairs=tie)

class Ranker(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode;self.body=nn.Sequential(nn.Linear(59,32),nn.GELU(),nn.Linear(32,8),nn.Tanh())
        kind=mode.split('-',1)[1]
        if kind=='classical':
            self.quantum=nn.Sequential(nn.Linear(8,4),nn.GELU());self.head=nn.Linear(4,1)
        else:
            q={'phase':'phase','ry':'ry','trig':'classical-trig','product':'product-ablation','wide':'wide-phase'}[kind]
            self.quantum=TorchContinuumCircuit(q,library=LIB,observables=WIDE_OBS if kind=='wide' else OBS)
            if kind in ('phase','product','wide'):
                self.quantum.engine.plan=PhaseProductDAG(self.quantum.engine.plan,LIB)
            self.head=nn.Linear(23,1)
    def forward(self,x):return self.head(self.quantum(self.body(x))).squeeze(-1)
    @property
    def geometry(self):return self.mode.startswith('geom-')

@torch.no_grad()
def metrics(model,data):
    model.eval();a,b,u,v=data;loss=correct=ties=0
    for i in range(0,len(a),128):
        p,q=model(a[i:i+128]),model(b[i:i+128])
        loss+=float(F.softplus(q-p).sum());correct+=int((p>q).sum());ties+=int((p==q).sum())
    return dict(pair_loss=loss/len(a),pair_accuracy=correct/len(a),ties=ties,pairs=len(a))

def fit(mode,seed,train,val,epochs,out):
    torch.manual_seed(seed);m=Ranker(mode);opt=torch.optim.AdamW(m.parameters(),lr=.002)
    kind='geometry' if m.geometry else 'base';a,b,u,v=train[kind];valid=val[kind]
    rng=torch.Generator().manual_seed(seed+1);history=[];best=None;time_train=0.;steps=0
    for epoch in range(1,epochs+1):
        m.train()
        for ids in torch.randperm(len(a),generator=rng).split(128):
            start=time.perf_counter();opt.zero_grad(set_to_none=True);p=m(a[ids]);q=m(b[ids])
            loss=F.softplus(q-p).mean()+.1*(F.smooth_l1_loss(p,-u[ids])+F.smooth_l1_loss(q,-v[ids]))
            loss.backward();opt.step();time_train+=time.perf_counter()-start;steps+=1
        z=metrics(m,valid);history.append(dict(epoch=epoch,steps=steps,train_seconds=time_train,**z))
        if best is None or z['pair_loss']<best[0]:best=(z['pair_loss'],epoch,{k:v.detach().clone() for k,v in m.state_dict().items()})
    m.load_state_dict(best[2]);m.eval();name=f'{mode}-{seed}.npz';np.savez_compressed(out/name,**{k:v.numpy() for k,v in best[2].items()})
    result=dict(mode=mode,seed=seed,params=sum(v.numel() for v in m.parameters()),best_epoch=best[1],
       history=history,validation=metrics(m,valid),weights_file=name,weight_sha256=sha(out/name),train_seconds=time_train)
    print(mode,seed,'validation',round(result['validation']['pair_accuracy'],4),round(result['validation']['pair_loss'],5),'sec',round(time_train,2),flush=True)
    return m,result

def geometry_order(ctx,g,aa):
    def key(a):
        ch=c.children(ctx,g,a)
        costs=[obligation_chart(cx,gx).lookup(gx) for cx,gx in ch]
        unknown=sum(v is None for v in costs)
        cost=sum(64 if v is None else v[0] for v in costs)
        return (c.tier(a),unknown,cost,sum(c.size(gx) for cx,gx in ch))
    return sorted(aa,key=key)

def make_rank(model,certificate_priority=False):
    cache={};stats=dict(scores=0,calls=0)
    @torch.no_grad()
    def rank(ctx,g,aa):
        aa=sorted(aa,key=c.tier)
        for tier,grp in itertools.groupby(aa,key=c.tier):
            group=tuple(grp)
            if tier==0 or len(group)==1:yield from group;continue
            k=(ctx,g,group)
            if k not in cache:
                x=torch.tensor([features(ctx,g,a,model.geometry) for a in group],dtype=torch.float32)
                s=model(x).tolist();stats['calls']+=1;stats['scores']+=len(s)
                def priority(i):
                    a=group[i]
                    if not certificate_priority:return (0,-s[i])
                    ch=c.children(ctx,g,a)
                    verified=all(obligation_chart(cx,gx).lookup(gx) is not None for cx,gx in ch)
                    return (int(not verified),-s[i])
                cache[k]=tuple(group[i] for i in sorted(range(len(group)),key=priority))
            yield from cache[k]
    return rank,stats

def run_rows(rows,rank_factory,cap,shortcut=False,symbolic=False,proofs=None):
    original={k:getattr(c,k) for k in ('closure','size','depth','atoms','facts')}
    for k,v in original.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    obligation_chart.cache_clear();features.cache_clear()
    start=time.perf_counter();results=[]
    try:
        for r in rows:
            goal=r['formula'];rank,stats=rank_factory()
            begin=time.perf_counter()
            if symbolic:p,n=ind.symbolic_search(goal,cap)
            elif shortcut:p,n=budgeted_rollout(goal,cap,rank,True)
            else:p,n=c.rollout((),goal,cap,rank)
            if p is not None:
                assert r['expected'] and ind.check_proof(goal,p),r['id']
                if proofs is not None:proofs.append((goal,p))
            assert n<=cap
            results.append(dict(id=r['id'],family=r['family'],expected=r['expected'],proved=p is not None,
                nodes=n,proof_hash=digest(p) if p is not None else None,seconds=time.perf_counter()-begin,**stats))
    finally:
        for k,v in original.items():setattr(c,k,v)
    return dict(proved=sum(r['proved'] for r in results),positive_nodes=sum(r['nodes'] for r in results if r['expected']),
        total_nodes=sum(r['nodes'] for r in results),seconds=time.perf_counter()-start,rows=results)

def budgeted_rollout(goal,budget,rank=None,shortcut=True,compact=False):
    """Same typed search, with optional sound local chart witness.

    Charge every shortcut its full tree-constructor count, instead of treating
    a certificate as a free expansion. This is a conservative mixed work
    counter, not exactly the baseline proof-state node definition.
    """
    nodes=0
    def go(ctx,g,depth,path):
        nonlocal nodes
        key=(ctx,g)
        if depth<=0 or key in path or len(ctx)>t.MAX_CONTEXT or nodes>=budget:return None
        if shortcut:
            hit=obligation_chart(ctx,g).lookup(g)
            if hit is not None:
                cost,term=hit
                if compact:
                    from axiom_gtc.proof_obligation_geometry import share_proof,proof_size
                    term=share_proof(term,len(ctx));cost=proof_size(term)
                if nodes+cost<=budget:
                    assert ind.infer_index(term,ctx)==g
                    nodes+=cost;return term
        nodes+=1;avail=t.actions(ctx,g)
        if rank is not None:avail=rank(ctx,g,avail)
        path=path|{key}
        def sub(cx,gx):return go(cx,gx,depth-1,path)
        for op,i in avail:
            term=None
            if op=='exact':term=H(i)
            elif op=='false':term=('absurd',g,H(i))
            elif op=='intro':
                u=sub(ctx+(g[1],),g[2])
                if u:term=L(g[1],u)
            elif op=='split':
                u=sub(ctx,g[1]);v=sub(ctx,g[2]) if u else None
                if u and v:term=Pair(u,v)
            elif op=='apply':
                u=sub(ctx,ctx[i][1])
                if u:term=App(H(i),u)
            elif op=='expand':
                h=ctx[i];u=sub(ctx+(h[1],h[2]),g)
                if u:term=('let',Fst(H(i)),('let',Snd(H(i)),u))
            elif op=='derive':
                h=ctx[i];j=ctx.index(h[1]);u=sub(ctx+(h[2],),g)
                if u:term=('let',App(H(i),H(j)),u)
            elif op=='cases':
                h=ctx[i];u=sub(ctx+(h[1],),g);v=sub(ctx+(h[2],),g) if u else None
                if u and v:term=Case(H(i),u,v)
            elif op in ('left','right'):
                u=sub(ctx,g[1 if op=='left' else 2])
                if u:term=('inl',u,g[2]) if op=='left' else ('inr',g[1],u)
            if term is not None:return term
            if nodes>=budget:break
        return None
    term=go((),goal,t.DEPTH,set())
    if term is not None:assert ind.check_proof(goal,term)
    return term,nodes

def factory_static(fn):return lambda:(fn,dict(scores=0,calls=0))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--epochs',type=int,default=40);args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    parts=t.dataset();known,source_counts=all_known(parts);before=len(known)
    aug,known=certified_family_panel(stress.templates,known,729201,15,max_tokens=72)
    valaug,known=certified_family_panel(stress.templates,known,729202,5,max_tokens=72)
    devroots=augmentation(aug);valroots=augmentation(valaug)
    trainrows=parts['train']+devroots;validrows=parts['validation']+valroots
    train,seen,trainmeta=make_labeled(trainrows);val,_,valmeta=make_labeled(validrows,seen)
    tr,trstats=pairs(train);va,vastats=pairs(val)
    # Construct and seal the independently certified panel before fitting.
    test,known=certified_family_panel(new_templates,known,729301,12)
    neg,known=negatives(known,729302,24);test+=neg;random.Random(729303).shuffle(test)
    for r in test:
        if r['expected']:assert ind.check_proof(r['formula'],r['certificate'])
        else:assert ind.verify_model(r['formula'],r['countermodel'])
    panel=out/'sealed-panel.json.gz'
    panel.write_bytes(gzip.compress(json.dumps(test,separators=(',',':')).encode(),mtime=0))
    train_meta=dict(train_roots=len(trainrows),validation_roots=len(validrows),training_augmented_traces=len(devroots),
        validation_augmented_traces=len(valroots),train=trainmeta,validation=valmeta,train_pairs=trstats,validation_pairs=vastats,
        known_alpha_roots=before,stored_panel_sources=source_counts,panel_sha256=sha(panel),
        positive=sum(r['expected'] for r in test),negative=len(neg))
    print('DATA',train_meta,flush=True)
    models={};runs=[]
    for seed in SEEDS:
        for mode in ARMS:
            m,r=fit(mode,seed,tr,va,args.epochs,out);models[(mode,seed)]=m;runs.append(r)
    # Admission is selected by pairwise validation loss before scoring test.
    geom_phase=[r for r in runs if r['mode'] in ('geom-phase','geom-wide')]
    chosen=min(geom_phase,key=lambda r:r['validation']['pair_loss'])
    chosen_classical=min((r for r in runs if r['mode'] in ('geom-classical','geom-trig')),key=lambda r:r['validation']['pair_loss'])
    selected=dict(phase=[chosen['mode'],chosen['seed']],classical=[chosen_classical['mode'],chosen_classical['seed']])
    proofs={'independent_witnesses':{'heldout':[(r['formula'],r['certificate']) for r in test if r['expected']]}}
    result=dict(scope='Fresh alpha-disjoint roots, immutable sealed witnesses; same 59 features and matched node caps; new templates unseen in training; no test selection',data=train_meta,training=runs,selected=selected,results={})
    # Prior frozen rankers, same proof engine, same feature cache, no memory.
    from scripts.benchmark_r4_stem_lifetime import pure_sources,Ranker as FrozenRanker
    _,_,n,_=pure_sources()
    old_models={}
    for seed in (261264,261265):
        for kind in ('hybrid','classical'):
            p=ROOT/f'benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{kind}-{seed}.npz'
            old_models[(kind,seed)]=FrozenRanker(p,kind,n)
    factories={'symbolic':factory_static(None),'structural':factory_static(c.heuristic),'geometry_order':factory_static(geometry_order)}
    for (mode,seed),m in models.items():factories[f'{mode}-{seed}']=lambda m=m:make_rank(m)
    for (kind,seed),m in old_models.items():factories[f'frozen-{kind}-{seed}']=lambda m=m:fast.fast_rank(m)
    factories['selected-phase-cert-priority']=lambda:make_rank(models[tuple(selected['phase'])],True)
    factories['selected-classical-cert-priority']=lambda:make_rank(models[tuple(selected['classical'])],True)
    factories['chart-shortcut-phase']=lambda:make_rank(models[tuple(selected['phase'])],True)
    factories['chart-shortcut-classical']=lambda:make_rank(models[tuple(selected['classical'])],True)
    factories['chart-shortcut-geometry']=factory_static(geometry_order)
    for cap in CAPS:
        result['results'][str(cap)]={}
        for name,f in factories.items():
            terms=[];r=run_rows(test,f,cap,shortcut=name.startswith('chart-shortcut'),symbolic=name=='symbolic',proofs=terms if cap==128 else None)
            result['results'][str(cap)][name]=r
            if cap==128:proofs[name]={'heldout':terms}
            print(cap,name,r['proved'],r['positive_nodes'],round(r['seconds'],3),flush=True)
        (out/'research-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    # Independently regenerate refutations, not merely count abstentions.
    ref=[]
    for r in neg:
        w,n=integrated.countermodel(r['formula'])
        assert w is not None and ind.verify_model(r['formula'],w)
        ref.append(dict(id=r['id'],tested=n,countermodel=w))
    result['independent_refutations']=ref
    result['lean_exported']=t.export_lean(proofs,out/'proofs.lean')
    (out/'research-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
