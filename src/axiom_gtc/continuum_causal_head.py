"""Opt-in trainable last FFN for the existing frozen character Transformer.

All preceding attention, embeddings, first FFN, final norm and vocab head
remain immutable. New head weights are independent artifacts; no default
checkpoint is overwritten.
"""
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import erf
from .frozen_hybrid_inference import FrozenCausalModel
from .continuum_phase_features import ContinuumPhaseFeatures, ClassicalTrigFeatures, WideContinuumPhaseFeatures
from .analytic_pauli_trie import AnalyticTrie

MODES=("wide-phase","phase","phase-fixed","product-ablation","classical-trig","ry","gelu")


def frozen_trunk(model,tokens):
    tokens=np.asarray(tokens)
    if tokens.ndim!=2 or not 1<=tokens.shape[0]<=1024 or not 1<=tokens.shape[1]<=len(model.w['position.weight']) or not np.issubdtype(tokens.dtype,np.integer) or np.any(tokens<0) or np.any(tokens>=len(model.w['token.weight'])):
        raise ValueError("token domain")
    x=model.w['token.weight'][tokens]+model.w['position.weight'][:tokens.shape[1]]
    x=x+model.attention(model.norm(x,'block1.norm1'),'block1.attn')
    z=model.norm(x,'block1.norm2')
    h=model.lin(z,'block1.ffn.0')
    h=h*.5*(1+erf(h/np.sqrt(2)))
    x=x+model.lin(h,'block1.ffn.2')
    x=x+model.attention(model.norm(x,'block2.norm1'),'block2.attn')
    return x,model.norm(x,'block2.norm2')


def final_logits(model,x):
    return model.lin(model.norm(x,'norm'),'head')


def make_engine(mode,library=None):
    if mode=='wide-phase':return WideContinuumPhaseFeatures(library=library)
    if mode=='phase':return ContinuumPhaseFeatures(library=library)
    if mode=='phase-fixed':return ContinuumPhaseFeatures(library=library,data_edges=False)
    if mode=='product-ablation':return ContinuumPhaseFeatures(library=library,interference=False)
    if mode=='classical-trig':return ClassicalTrigFeatures()
    if mode=='ry':return AnalyticTrie()
    if mode=='gelu':return None
    raise ValueError("mode")


def init_head(mode,seed,source=None,warm=False):
    rng=np.random.default_rng(seed)
    if mode not in MODES:raise ValueError("mode")
    if warm:
        if mode!='ry' or source is None or source.sparse:
            raise ValueError("warm RY requires dense original checkpoint")
        return {k:np.array(source.w['block2.ffn.'+v],dtype=float,copy=True) for k,v in (
            ('wi','input.weight'),('bi','input.bias'),('theta','circuit.theta'),('wo','output.weight'),('bo','output.bias'))}
    d=16 if mode=='gelu' else 8
    features=16 if mode=='gelu' else 23
    w={'wi':rng.uniform(-1/np.sqrt(32),1/np.sqrt(32),(d,32)),'bi':np.zeros(d),
       'wo':rng.uniform(-1/np.sqrt(features),1/np.sqrt(features),(32,features)),'bo':np.zeros(32)}
    if mode!='gelu':w['theta']=rng.normal(0,.2,16)
    return w


def validate_head(mode,w):
    if mode not in MODES:raise ValueError("head mode")
    d=16 if mode=='gelu' else 8;f=16 if mode=='gelu' else 23
    shapes={'wi':(d,32),'bi':(d,),'wo':(32,f),'bo':(32,)}
    if mode!='gelu':shapes['theta']=(16,)
    if set(w)!=set(shapes) or any(np.asarray(w[k]).shape!=s or not np.isfinite(w[k]).all() for k,s in shapes.items()):
        raise ValueError("head weights")


def head_forward(mode,engine,w,z):
    a=z@w['wi'].T+w['bi']
    if mode=='gelu':
        u=a;f=a*.5*(1+erf(a/np.sqrt(2)))
    else:
        u=np.tanh(a);f=engine.features(u,w['theta'])
    return f@w['wo'].T+w['bo'],u,f


def loss_grad(model,mode,engine,w,x,z,target):
    y,u,f=head_forward(mode,engine,w,z)
    q=x+y
    std=np.sqrt(q.var(1,keepdims=True)+1e-5);h=(q-q.mean(1,keepdims=True))/std
    nw=model.w['norm.weight'];nb=model.w['norm.bias'];hw=model.w['head.weight'];hb=model.w['head.bias']
    logits=(h*nw+nb)@hw.T+hb
    logits-=logits.max(1,keepdims=True);p=np.exp(logits);s=p.sum(1)
    loss=float((np.log(s)-logits[np.arange(len(target)),target]).mean())
    p/=s[:,None];p[np.arange(len(target)),target]-=1;p/=len(target)
    d=(p@hw)*nw;dy=(d-d.mean(1,keepdims=True)-h*(d*h).mean(1,keepdims=True))/std
    g={'wo':dy.T@f,'bo':dy.sum(0)}
    df=dy@w['wo']
    if mode=='gelu':
        du=df*(.5*(1+erf(u/np.sqrt(2)))+u*np.exp(-u*u/2)/np.sqrt(2*np.pi))
    else:
        du,g['theta']=engine.joint_gradient(u,w['theta'],df)
        du=du*(1-u*u)
    g['wi']=du.T@z;g['bi']=du.sum(0)
    return loss,g


class ContinuumCausalModel:
    """Load verified frozen trunk and separately trained head weights."""
    def __init__(self,checkpoint,head,*,library=None):
        self.model=FrozenCausalModel(checkpoint,'compiled-native')
        with np.load(head,allow_pickle=False) as a:
            self.mode=str(a['mode'].item())
            expected=str(a['source_sha256'].item())
            self.w={k:np.asarray(a[k],dtype=float) for k in a.files if k not in ('mode','source_sha256')}
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()!=expected:
            raise ValueError("source checkpoint mismatch")
        validate_head(self.mode,self.w)
        self.engine=make_engine(self.mode,library)

    def __call__(self,tokens):
        x,z=frozen_trunk(self.model,tokens)
        rows=z.reshape(-1,32)
        v=np.concatenate([head_forward(self.mode,self.engine,self.w,rows[i:i+1024])[0] for i in range(0,len(rows),1024)])
        return final_logits(self.model,x+v.reshape(x.shape))
