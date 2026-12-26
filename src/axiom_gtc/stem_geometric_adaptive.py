"""Opt-in geometry and causal adaptive quantum routing for the STEM planner.

The trained STEM vocabulary and controlled keyword curriculum live in the
benchmark. This module has no task-name or formula lookup.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .hybrid_quantum_transformer import Block
from .sparse_causal_quantum_ffn import SparseCausalQuantumFFN
from .geometric_transformer_compression import apply_plan
from .geometric_attention_padding import enable_padded_geometry

LENGTH=40
DIMENSION=48

class AdaptiveCausalQuantumFFN(nn.Module):
    """Causal novelty gating only at stride anchors, bounded maximum interval.

    Novelty is mean squared projected latent change from the previous candidate
    anchor. Only the current and past hidden states determine whether a circuit
    is evaluated. Non-anchor positions reuse the most recent evaluated output.
    No extra training parameters or differentiable threshold claim.
    """
    def __init__(self,source,threshold,force_every=3):
        super().__init__()
        if not isinstance(source,SparseCausalQuantumFFN):raise ValueError('sparse quantum FFN required')
        if not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or threshold<0:raise ValueError('nonnegative novelty threshold')
        if type(force_every) is not int or not 1<=force_every<=6:raise ValueError('forced anchor interval')
        self.spacing=source.spacing;self.threshold=float(threshold);self.force_every=force_every
        self.input=source.input;self.circuit=source.circuit;self.qout=source.qout;self.output=source.output
        self.last_count=0;self.last_fixed_count=0;self.last_eligible_count=0

    @staticmethod
    def novelty(raw):
        return (raw[:,1:]-raw[:,:-1]).square().mean(-1)

    def anchor_mask(self,raw,valid):
        b,a,_=raw.shape
        mask=torch.zeros((b,a),dtype=torch.bool,device=raw.device)
        mask[:,0]=True
        if a>1:mask[:,1:]=self.novelty(raw)>=self.threshold
        mask[:,::self.force_every]=True
        mask &= valid
        # The first route is defined even for an all-padding control.
        mask[:,0]=True
        return mask

    def forward(self,x,valid):
        raw=self.input(x);local=F.gelu(raw);b,t,_=raw.shape
        short=raw[:,::self.spacing,:];eligible=valid[:,::self.spacing]
        mask=self.anchor_mask(short,eligible)
        self.last_count=int(mask.sum());self.last_fixed_count=mask.numel()
        self.last_eligible_count=int(eligible.sum())
        selected=torch.tanh(short[mask])
        f=self.qout(self.circuit(selected))
        routed=torch.zeros_like(short);routed[mask]=f
        # cummax over nonnegative anchor indices; first anchor always present.
        indices=torch.arange(short.shape[1],device=x.device).expand(b,-1)
        recent=torch.cummax(torch.where(mask,indices,torch.zeros_like(indices)),dim=1).values
        latest=routed.gather(1,recent[:,:,None].expand(-1,-1,8))
        return self.output(local+latest[:,torch.arange(t,device=x.device)//self.spacing,:])

class GeometricPlanTransformer(nn.Module):
    """State-dict-compatible original PlanTransformer and opt-in geometry."""
    def __init__(self,vocab_size,mode,pad_index):
        super().__init__()
        if type(vocab_size) is not int or vocab_size<2 or mode not in ('hybrid','classical') or type(pad_index) is not int or not 0<=pad_index<vocab_size:raise ValueError('planner domain')
        self.mode=mode;self.vocab_size=vocab_size;self.pad_index=pad_index;d=DIMENSION
        self.token=nn.Embedding(vocab_size,d);self.position=nn.Embedding(LENGTH,d)
        self.block1=Block(d,4,nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,d)))
        self.block2=Block(d,4,nn.Identity());self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,vocab_size)
        self.block2.ffn=SparseCausalQuantumFFN(d,4) if mode=='hybrid' else nn.Sequential(nn.Linear(d,10),nn.GELU(),nn.Linear(10,d))

    def forward(self,t):
        if not isinstance(t,torch.Tensor) or t.dtype!=torch.long or t.ndim!=2 or not 1<=t.shape[1]<=LENGTH or not 1<=t.numel()<=1024:raise ValueError('planner context domain')
        x=self.token(t)+self.position(torch.arange(t.shape[1],device=t.device))[None,:,:]
        x=self.block1(x)
        if isinstance(self.block2.ffn,AdaptiveCausalQuantumFFN):
            x=x+self.block2.attn(self.block2.norm1(x))
            x=x+self.block2.ffn(self.block2.norm2(x),t!=self.pad_index)
        else:x=self.block2(x)
        return self.head(self.norm(x))

def build_plan_model(vocab_size,mode,plan=None,threshold=None,*,pad_index=0,padded=True,force_every=3):
    """Build architecture from an explicit rank plan and threshold, not weights."""
    model=GeometricPlanTransformer(vocab_size,mode,pad_index)
    if plan is not None:
        apply_plan(model,plan,initialize=False)
        if padded and plan['method']=='geometry':enable_padded_geometry(model)
    if threshold is not None:
        if mode!='hybrid':raise ValueError('quantum novelty threshold requires hybrid mode')
        model.block2.ffn=AdaptiveCausalQuantumFFN(model.block2.ffn,threshold,force_every)
    return model

def load_plan_model(checkpoint,config):
    """Numeric NPZ checkpoint only; all config comes from explicit manifest."""
    model=build_plan_model(len(config['vocabulary']),config['mode'],config.get('plan'),config.get('threshold'),pad_index=config['vocabulary'].index('PAD'),padded=config.get('padded',True),force_every=config.get('force_every',3))
    with np.load(Path(checkpoint),allow_pickle=False) as data:model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files},strict=True)
    model.eval()
    return model

def canonicalize_prompt(prompt):
    """Only for the explicit unordered-keyword/role-pair prompt grammar."""
    p=list(prompt)
    if not p or p[0]!='task' or p.count('given')!=1 or p.count('solve')!=1 or p[-1]!='solve':raise ValueError('controlled prompt grammar')
    i=p.index('given');j=p.index('solve');fields=p[i+1:j]
    if i<3 or len(fields)%2:raise ValueError('controlled prompt grammar')
    pairs=list(zip(fields[::2],fields[1::2]))
    if len(set(role for _,role in pairs))!=len(pairs) or len(set(slot for slot,_ in pairs))!=len(pairs):raise ValueError('duplicate role or slot')
    return p[:2]+sorted(p[2:i])+['given']+[t for pair in sorted(pairs,key=lambda q:q[1]) for t in pair]+['solve']

@torch.no_grad()
def generate_plan(model,prompt,vocabulary,canonicalize=True,max_steps=20):
    """Greedy accepted vocabulary tokens, no verification or formula lookup."""
    if type(max_steps) is not int or not 1<=max_steps<=20:raise ValueError('generation budget')
    vocabulary=list(vocabulary);idx={v:i for i,v in enumerate(vocabulary)}
    if len(idx)!=len(vocabulary) or 'EOS' not in idx or 'PAD' not in idx:raise ValueError('vocabulary')
    p=canonicalize_prompt(prompt) if canonicalize else list(prompt)
    if not 1<=len(p)<LENGTH or any(v not in idx or v in ('PAD','EOS') for v in p):raise ValueError('prompt domain')
    tokens=[idx[v] for v in p];output=[];model.eval()
    for _ in range(min(max_steps,LENGTH-len(tokens)+1)):
        z=model(torch.tensor(tokens,dtype=torch.long)[None,:])[0,-1]
        token=int(z.argmax());output.append(vocabulary[token])
        if vocabulary[token]=='EOS':break
        tokens.append(token)
        if len(tokens)>LENGTH:break
    return output
