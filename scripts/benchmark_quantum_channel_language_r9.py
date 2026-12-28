"""Quantum-native recurrent predictive memory: fixed-budget comparisons.

Historical pinned character corpus, two independent initialization seeds,
matched data/optimizer. New architectures start from scratch. Game arms
use explicit bounded adversarial reweighting over three history-length groups.
"""
from pathlib import Path
import argparse,hashlib,json,math,statistics,time
import numpy as np
import torch
from torch.nn import functional as F
from axiom_gtc.quantum_channel_language import (QuantumChannelLM,ClassicalGRULM,
    ClassicalChannelLM,AdversarialGroupGame,QuantumInstrumentLM,ClassicalInstrumentLM,ConditionalInstrumentLM,BigramResidualGRU,FactorizedConditionalInstrumentLM)
from benchmark_r4_hybrid_lifetime import data,blocks,sha

ROOT=Path(__file__).resolve().parents[1]
ARMS=('q30','q31','q32','q31-game','q31-dephased','markov31','gru','gru-game')
SEEDS=(942101,942102)

def build(mode,vocab=27):
    if mode.startswith('fci'):return FactorizedConditionalInstrumentLM(vocab,int(mode[3:5]),mode='dephased' if 'dephased' in mode else 'quantum')
    if mode.startswith('fcl'):return FactorizedConditionalInstrumentLM(vocab,int(mode[3:5]),mode='classical')
    if mode.startswith('ci'):return ConditionalInstrumentLM(vocab,int(mode[2]),mode='dephased' if 'dephased' in mode else 'quantum')
    if mode.startswith('clci'):return ConditionalInstrumentLM(vocab,int(mode[4]),mode='classical')
    if mode.startswith('prior-gru'):return BigramResidualGRU(vocab,16,21)
    if mode.startswith('i'):return QuantumInstrumentLM(vocab,int(mode[1:3]),dephased='dephased' in mode)
    if mode.startswith('cinst'):return ClassicalInstrumentLM(vocab,int(mode[5:]))
    if mode.startswith('q'):
        d=int(mode[1:3])
        return QuantumChannelLM(vocab,d,dephased='dephased' in mode)
    if mode.startswith('markov'):return ClassicalChannelLM(vocab,int(mode[6:]))
    if mode.startswith('gru'):return ClassicalGRULM(vocab,16,21)
    raise ValueError(mode)

def groups(length):
    return torch.clamp(torch.arange(length)*3//length,0,2)

def arrays(part):
    x,y,m=blocks(part)
    return torch.from_numpy(x).long(),torch.from_numpy(y).long(),torch.from_numpy(m)

def distribution_loss(p,y):
    # All models return normalized conditional categorical probabilities.
    # Tiny clamp is numerical only, quantum readout already has a fixed POVM floor.
    return -torch.log(p.clamp_min(1e-12)).gather(-1,y.unsqueeze(-1)).squeeze(-1)

@torch.no_grad()
def evaluate(model,part,batch=16):
    x,y,m=part
    sums=np.zeros(3);counts=np.zeros(3,dtype=int);correct=np.zeros(3,dtype=int)
    sum_prob=np.zeros(model.vocab);sum_entropy=0.;mass_error=0.;start=time.perf_counter()
    for i in range(0,len(x),batch):
        tok=x[i:i+batch];target=y[i:i+batch];mask=m[i:i+batch];p=model(tok)
        if not torch.isfinite(p).all() or p.min()<-2e-6:raise ArithmeticError("invalid predictive probabilities")
        mass_error=max(mass_error,float((p.sum(-1)-1).abs().max()))
        loss=distribution_loss(p,target);pred=p.argmax(-1)
        for g in range(3):
            use=mask & (groups(p.shape[1])[None,:]==g)
            sums[g]+=float(loss[use].sum());counts[g]+=int(use.sum());correct[g]+=int((pred[use]==target[use]).sum())
        pv=p[mask].double().clamp_min(1e-15)
        sum_prob+=pv.sum(0).numpy();sum_entropy+=float(-(pv*pv.log()).sum())
    n=int(counts.sum());probs=sum_prob/n;entropy=-np.sum(probs*np.log(probs));conditional=sum_entropy/n
    return dict(nll=float(sums.sum()/n),perplexity=math.exp(sums.sum()/n),accuracy=float(correct.sum()/n),
        targets=n,group_nll=(sums/counts).tolist(),worst_group_nll=float(np.max(sums/counts)),
        group_accuracy=(correct/counts).tolist(),conditional_entropy_nats=conditional,
        marginal_entropy_nats=float(entropy),predictive_context_information_nats=float(entropy-conditional),
        max_probability_mass_error=mass_error,seconds=time.perf_counter()-start)

def sequence_indices(n,steps,batch,seed):
    rng=np.random.default_rng(seed);buf=np.empty(0,dtype=int);out=[]
    for _ in range(steps):
        if len(buf)<batch:buf=np.concatenate((buf,rng.permutation(n)))
        out.append(torch.from_numpy(buf[:batch].copy()).long());buf=buf[batch:]
    return out

def train(mode,seed,ds,steps,batch,indices,out):
    torch.manual_seed(seed);model=build(mode)
    if hasattr(model,'set_bigram_prior'):
        tx,ty,tm=ds[0];prior=np.full((model.vocab,model.vocab),.1)
        np.add.at(prior,(tx[tm].numpy(),ty[tm].numpy()),1.)
        model.set_bigram_prior(prior)
    opt=torch.optim.Adam(model.parameters(),lr=.006)
    game=AdversarialGroupGame() if mode.endswith('game') else None
    x,y,m=ds[0];time_train=0.;history=[];best=None;recent=[]
    for step,ids in enumerate(indices,1):
        tic=time.perf_counter()
        opt.zero_grad(set_to_none=True);p=model(x[ids]);loss=distribution_loss(p,y[ids])
        mask=m[ids];g=groups(p.shape[1])
        gl=torch.stack([loss[mask & (g[None,:]==j)].mean() for j in range(3)])
        if game is not None:
            objective=(gl*game.weights().to(gl.dtype)).sum();game.update(gl)
        else:objective=loss[mask].mean()
        objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        lr=.006*(.25+.75*(1+math.cos(math.pi*(step-1)/steps))/2)
        for param in opt.param_groups:param['lr']=lr
        opt.step();time_train+=time.perf_counter()-tic;recent.append(float(objective.detach()))
        if step%100==0 or step==steps:
            val=evaluate(model,ds[1],batch)
            # All architectures selected by the same validation log loss.
            history.append(dict(update=step,train_seconds=time_train,mean_train_objective=float(np.mean(recent[-100:])),
                                validation=val,game_weights=game.weights().tolist() if game else None))
            if best is None or val['nll']<best[0]:best=(val['nll'],step,{k:v.detach().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]);model.eval();test=evaluate(model,ds[2],batch);val=evaluate(model,ds[1],batch)
    path=out/f'{mode}-{seed}.npz';np.savez_compressed(path,**{k:v.numpy() for k,v in best[2].items()})
    confirm=build(mode)
    with np.load(path) as a:confirm.load_state_dict({k:torch.from_numpy(a[k].copy()) for k in a.files})
    with torch.no_grad():err=float((confirm(ds[2][0][:8])-model(ds[2][0][:8])).abs().max())
    assert err==0
    print(mode,seed,'val',round(val['perplexity'],5),'test',round(test['perplexity'],5),'acc',round(test['accuracy'],5),
          'worst',round(test['worst_group_nll'],5),'seconds',round(time_train,2),flush=True)
    return dict(mode=mode,seed=seed,params=sum(v.numel() for v in model.parameters()),best_update=best[1],
        train_seconds=time_train,steps=steps,history=history,validation=val,test=test,weights_file=path.name,
        weights_sha256=sha(path),reload_error=err)

def ngram(parts,order=3,alpha=.1):
    train,valid,test=parts
    counts={}
    for i in range(order-1,len(train)-1):
        key=tuple(train[i-order+2:i+1]) if order>1 else ()
        if key not in counts:counts[key]=np.full(27,alpha)
        counts[key][train[i+1]]+=1
    fallback=np.bincount(train,minlength=27)+alpha
    nll=correct=0
    for i in range(len(test)-1):
        key=tuple(test[max(0,i-order+2):i+1]) if order>1 else ()
        v=counts.get(key,fallback);p=v/v.sum();nll-=math.log(p[test[i+1]]);correct+=p.argmax()==test[i+1]
    return dict(order=order,smoothing=alpha,targets=len(test)-1,perplexity=math.exp(nll/(len(test)-1)),accuracy=correct/(len(test)-1))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True,type=Path);parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--batch',type=int,default=16);parser.add_argument('--arms',default=','.join(ARMS));parser.add_argument('--seeds',type=int,default=2)
    a=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    parts,bounds=data();ds=[arrays(q) for q in parts];a.out.mkdir(parents=True,exist_ok=True)
    result=dict(scope="new quantum-channel and classical recurrent architectures trained from scratch on pinned character corpus",
        torch=torch.__version__,steps=a.steps,batch=a.batch,splits=bounds,selection="minimum validation NLL only",
        ngram=[ngram(parts,order) for order in (2,3)],rows=[])
    for seed in SEEDS[:a.seeds]:
        indices=sequence_indices(len(ds[0][0])-1,a.steps,a.batch,seed+100)
        for mode in a.arms.split(','):
            result['rows'].append(train(mode,seed,ds,a.steps,a.batch,indices,a.out))
            (a.out/'language-receipt.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=="__main__":main()
