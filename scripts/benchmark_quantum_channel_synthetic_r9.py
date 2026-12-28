"""Fresh independently generated quantum and classical sequence processes.

The quantum teacher uses exact dense density evolution in NumPy, not the
student branch implementation. Soft conditional distributions are available
to all students. A matched-family teacher is intentionally favorable to
quantum models; the unstructured and stochastic teachers are controls.
"""
from pathlib import Path
import argparse,json,math,time
import numpy as np
import torch
from axiom_gtc.quantum_channel_language import QuantumChannelLM,ClassicalGRULM,ClassicalChannelLM,QuantumInstrumentLM,ClassicalInstrumentLM
from benchmark_r4_hybrid_lifetime import sha

V=7
MODES=('i7','i8','i7-dephased','cinst7','gru','q7')
SEEDS=(947101,947102)


def make_teacher(kind,seed):
    rng=np.random.default_rng(seed)
    d=V
    z=np.exp(-2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)/np.sqrt(d)
    def unitary():
        if kind=='quantum-structured':
            a,b=rng.uniform(-np.pi,np.pi,(2,d));return np.diag(np.exp(1j*a))@z.conj().T@np.diag(np.exp(1j*b))@z
        a=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
        q,r=np.linalg.qr(a);return q*np.exp(-1j*np.angle(np.diag(r)))[None,:]
    if kind=='instrument':
        # Independently implemented complete Kraus instrument.
        us=np.stack([unitary() for _ in range(V)])
        read=unitary();initial=rng.normal(size=d)+1j*rng.normal(size=d);initial/=np.linalg.norm(initial)
        effects=rng.gamma(.45,1.,size=(V,d));effects/=effects.sum(0,keepdims=True)
        state0=initial
        def step(state,tokens):
            pre=state@read.T;post=pre*np.sqrt(effects[tokens]);post/=np.linalg.norm(post,axis=1,keepdims=True)
            state=np.einsum('bij,bj->bi',us[tokens],post)
            prob=abs(state@read.T)**2@effects.T
            return state,prob
        comm=float(np.linalg.norm(us[0]@us[1]-us[1]@us[0]))
    elif kind.startswith('quantum'):
        us=np.stack([unitary() for _ in range(V)])
        read=unitary();initial=rng.normal(size=d)+1j*rng.normal(size=d);initial/=np.linalg.norm(initial)
        reset=rng.normal(size=(V,d))+1j*rng.normal(size=(V,d));reset/=np.linalg.norm(reset,axis=1,keepdims=True)
        rr=np.einsum('vi,vj->vij',reset,reset.conj());r=rng.uniform(.04,.18,V)
        state0=np.outer(initial,initial.conj())
        def step(state,tokens):
            u=us[tokens];rate=r[tokens,None,None]
            state=(1-rate)*(u@state@u.conj().swapaxes(-1,-2))+rate*rr[tokens]
            prob=np.diagonal(read[None]@state@read.conj().T[None],axis1=-2,axis2=-1).real
            return state,prob
        comm=float(np.linalg.norm(us[0]@us[1]-us[1]@us[0]))
    elif kind=='stochastic':
        a=rng.gamma(.45,1,size=(V,d,d));a/=a.sum(1,keepdims=True)
        reset=rng.dirichlet(np.ones(d)*.5,size=V);r=rng.uniform(.04,.18,V)
        state0=rng.dirichlet(np.ones(d)*.5)
        read=rng.gamma(.7,1,size=(d,d));read/=read.sum(0,keepdims=True)
        def step(state,tokens):
            rate=r[tokens,None];state=(1-rate)*np.einsum('bij,bj->bi',a[tokens],state)+rate*reset[tokens]
            return state,state@read.T
        comm=None
    else:raise ValueError(kind)
    return state0,step,comm


def generate(teacher,seed,n,length):
    state0,step,_=teacher;rng=np.random.default_rng(seed)
    state=np.broadcast_to(state0,(n,*state0.shape)).copy()
    inp=np.empty((n,length),np.int64);target=np.empty_like(inp);p=np.empty((n,length,V),np.float32)
    token=rng.integers(V,size=n)
    for t in range(length):
        inp[:,t]=token;state,q=step(state,token)
        assert np.min(q)>-1e-12 and np.max(abs(q.sum(-1)-1))<2e-12
        q=np.maximum(q,0);q/=q.sum(-1,keepdims=True);p[:,t]=q
        token=(rng.random(n)[:,None]>np.cumsum(q,axis=1)).sum(1).clip(0,V-1)
        target[:,t]=token
    return tuple(torch.from_numpy(x) for x in (inp,target,p))

def build(mode):
    if mode=='gru':return ClassicalGRULM(V,5,5)
    if mode=='markov7':return ClassicalChannelLM(V,7)
    if mode=='cinst7':return ClassicalInstrumentLM(V,7)
    if mode.startswith('i'):return QuantumInstrumentLM(V,8 if mode=='i8' else 7,dephased=mode=='i7-dephased')
    return QuantumChannelLM(V,8 if mode=='q8' else 7,dephased=mode=='q7-dephased')

@torch.no_grad()
def metrics(model,data):
    model.eval();x,y,q=data;sums=truth=correct=targets=0;tv=0.
    for i in range(0,len(x),32):
        p=model(x[i:i+32]).clamp_min(1e-12);t=q[i:i+32]
        sums+=float(-(t*p.log()).sum());truth+=float(-(t*t.clamp_min(1e-12).log()).sum())
        tv+=float(.5*(p-t).abs().sum())
        correct+=int((p.argmax(-1)==y[i:i+32]).sum());targets+=t.shape[0]*t.shape[1]
    return dict(teacher_cross_entropy=sums/targets,teacher_entropy=truth/targets,excess_kl=(sums-truth)/targets,
                total_variation=tv/targets,sampled_accuracy=correct/targets,targets=targets)

def train(kind,mode,seed,ds,steps,out):
    torch.manual_seed(seed);m=build(mode);opt=torch.optim.Adam(m.parameters(),lr=.008)
    rng=np.random.default_rng(seed+100);x,y,q=ds[0];history=[];best=None;elapsed=0
    for step in range(1,steps+1):
        ids=rng.choice(len(x),16,replace=False);tic=time.perf_counter()
        opt.zero_grad(set_to_none=True);p=m(x[ids]).clamp_min(1e-12)
        loss=-(q[ids]*p.log()).sum(-1).mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step();elapsed+=time.perf_counter()-tic
        if step%100==0 or step==steps:
            z=metrics(m,ds[1]);history.append(dict(update=step,train_seconds=elapsed,validation=z))
            if best is None or z['excess_kl']<best[0]:best=(z['excess_kl'],step,{k:v.detach().clone() for k,v in m.state_dict().items()})
    m.load_state_dict(best[2]);m.eval();name=f'{kind}-{mode}-{seed}.npz';np.savez_compressed(out/name,**{k:v.numpy() for k,v in best[2].items()})
    short=metrics(m,ds[2]);long=metrics(m,ds[3])
    print(kind,mode,seed,'KL',round(short['excess_kl'],5),'long',round(long['excess_kl'],5),'s',round(elapsed,2),flush=True)
    return dict(mode=mode,seed=seed,params=sum(v.numel() for v in m.parameters()),best_update=best[1],
        short=short,long=long,history=history,train_seconds=elapsed,weights_file=name,weights_sha256=sha(out/name))

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);a.add_argument('--steps',type=int,default=400)
    a.add_argument('--seeds',type=int,default=2);v=a.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);v.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for j,kind in enumerate(('instrument','quantum-unstructured','stochastic')):
        seed=947001+j;teacher=make_teacher(kind,seed)
        ds=[generate(teacher,seed+1000+i,n,length) for i,(n,length) in enumerate(((384,12),(96,12),(160,12),(160,36)))]
        for s in SEEDS[:v.seeds]:
            runs=[]
            for mode in MODES:runs.append(train(kind,mode,s,ds,v.steps,v.out))
            rows.append(dict(teacher=kind,teacher_seed=seed,commutator_frobenius=teacher[2],runs=runs,
                split_seeds=[seed+1000+i for i in range(4)],training_context=12,long_test_context=36))
            (v.out/'synthetic-receipt.json').write_text(json.dumps(dict(scope="fresh simulated Born sequence teachers, teacher-matched and nonmatched controls; both students see soft targets",steps=v.steps,rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
