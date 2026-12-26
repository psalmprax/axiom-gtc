"""Opt-in real-factor compression of trained causal Transformer layers.

Baseline: global rank allocation over fused QKV/FFN SVD tails. Geometry
candidate: train-covariance metric and per-head bilinear QK score subspaces.
No change to the original Transformer, training or inference defaults.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


class FactorizedLinear(nn.Module):
    """Two actual learned factors, no reconstructed dense matrix in forward."""
    def __init__(self,in_features,out_features,rank,bias=True,*,dtype=None,device=None):
        super().__init__()
        if type(rank) is not int or not 1<=rank<=min(in_features,out_features):raise ValueError('factor rank')
        self.in_features=in_features;self.out_features=out_features;self.rank=rank
        self.right=nn.Linear(in_features,rank,bias=False,dtype=dtype,device=device)
        self.left=nn.Linear(rank,out_features,bias=bias,dtype=dtype,device=device)

    def forward(self,x):return self.left(self.right(x))

    def effective_weight(self):return self.left.weight@self.right.weight


def _metric(c):
    c=c.to(torch.float64);eps=max(float(c.diag().mean())*1e-3,1e-9)
    s,u=torch.linalg.eigh((c+c.T)/2);s=s.clamp_min(0)+eps
    return (u*s.sqrt())@u.T,(u*s.rsqrt())@u.T


def linear_decomposition(linear,cov=None):
    w=linear.weight.detach().double()
    if cov is None:a,b=torch.eye(w.shape[1],dtype=w.dtype,device=w.device),None
    else:a,b=_metric(cov)
    u,s,vh=torch.linalg.svd(w@a,full_matrices=False)
    return u,s,vh if b is None else vh@b


def linear_factor(linear,rank,cov=None,initialize=True):
    if rank is None:return linear
    out=FactorizedLinear(linear.in_features,linear.out_features,rank,linear.bias is not None,dtype=linear.weight.dtype,device=linear.weight.device)
    if initialize:
        u,s,v=linear_decomposition(linear,cov);r=s[:rank].sqrt()
        with torch.no_grad():
            out.left.weight.copy_(u[:,:rank]*r);out.right.weight.copy_(r[:,None]*v[:rank])
            if linear.bias is not None:out.left.bias.copy_(linear.bias)
    return out


def qk_decomposition(attn,cov):
    """Head score geometry with affine augmented input (bias included)."""
    d=attn.d;h=attn.heads;dh=d//h;w=attn.qkv.weight.detach().double();bias=attn.qkv.bias.detach().double()
    qa=torch.cat((w[:d],bias[:d,None]),1).reshape(h,dh,d+1)
    ka=torch.cat((w[d:2*d],bias[d:2*d,None]),1).reshape(h,dh,d+1)
    root,inv=_metric(cov)
    # Score kernel is q(x)·k(y)=x_aug^T A^T B y_aug. The product, not each
    # projection matrix separately, is the actual bilinear attention geometry.
    m=qa.transpose(1,2)@ka;u,s,vh=torch.linalg.svd(root@m@root,full_matrices=False)
    return u,s,vh,inv


class GeometricQKAttention(nn.Module):
    """Compress Q/K head dimension while retaining original V head width/scale."""
    def __init__(self,source,rank,value_rank=None,out_rank=None,cov=None,out_cov=None,initialize=True):
        super().__init__();self.d=source.d;self.heads=source.heads;self.head_rank=rank;dh=self.d//self.heads;self.value_dim=dh
        if type(rank) is not int or not 1<=rank<=dh:raise ValueError('QK head rank')
        dtype,device=source.qkv.weight.dtype,source.qkv.weight.device
        self.q=nn.Linear(self.d,self.heads*rank,dtype=dtype,device=device);self.k=nn.Linear(self.d,self.heads*rank,dtype=dtype,device=device)
        value=nn.Linear(self.d,self.d,dtype=dtype,device=device)
        if initialize:
            if cov is None:raise ValueError('QK covariance required')
            u,s,vh,inv=qk_decomposition(source,cov);r=s[:,:rank].sqrt()
            qa=(r[:,:,None]*u[:,:,:rank].transpose(1,2))@inv
            ka=(r[:,:,None]*vh[:,:rank,:])@inv
            qa=qa.reshape(-1,self.d+1);ka=ka.reshape(-1,self.d+1)
            with torch.no_grad():
                self.q.weight.copy_(qa[:,:-1]);self.q.bias.copy_(qa[:,-1]);self.k.weight.copy_(ka[:,:-1]);self.k.bias.copy_(ka[:,-1]);value.weight.copy_(source.qkv.weight[2*self.d:]);value.bias.copy_(source.qkv.bias[2*self.d:])
        self.value=linear_factor(value,value_rank,cov[:-1,:-1] if cov is not None else None,initialize)
        self.out=linear_factor(source.out,out_rank,out_cov,initialize)

    def forward(self,x):
        B,T,D=x.shape
        q=self.q(x).reshape(B,T,self.heads,self.head_rank).transpose(1,2)
        k=self.k(x).reshape(B,T,self.heads,self.head_rank).transpose(1,2)
        v=self.value(x).reshape(B,T,self.heads,self.value_dim).transpose(1,2)
        # Preserve the trained original score scale, even when Q/K rank shrinks.
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.,scale=1/math.sqrt(self.value_dim))
        return self.out(y.transpose(1,2).reshape(B,T,D))


def get_module(model,path):
    m=model
    for part in path.split('.'):m=getattr(m,part)
    return m


def set_module(model,path,value):
    parent,field=path.rsplit('.',1);setattr(get_module(model,parent),field,value)


def paths(mode):
    tail=('block2.ffn.0','block2.ffn.2') if mode=='classical' else ('block2.ffn.input','block2.ffn.output')
    return ('block1.attn.qkv','block1.attn.out','block2.attn.qkv','block2.attn.out','block1.ffn.0','block1.ffn.2',*tail)


def collect_covariances(model,batches):
    """Uncentered augmented input metric from explicitly supplied TRAIN batches."""
    sums={};counts={};handles=[];model.eval()
    def hook(path):
        def receive(module,args):
            x=args[0].detach().reshape(-1,module.in_features).double();z=torch.cat((x,torch.ones((len(x),1),dtype=x.dtype,device=x.device)),1)
            s=z.T@z;sums[path]=sums.get(path,torch.zeros_like(s))+s;counts[path]=counts.get(path,0)+len(x)
        return receive
    for p in paths(model.mode):handles.append(get_module(model,p).register_forward_pre_hook(hook(p)))
    try:
        with torch.no_grad():
            for batch in batches:model(batch)
    finally:
        for h in handles:h.remove()
    if set(sums)!=set(paths(model.mode)) or any(not v for v in counts.values()):raise ValueError('empty calibration')
    return {p:sums[p]/counts[p] for p in sums},counts


@dataclass(frozen=True)
class Choice:
    rank: object
    cost: int
    error: float


def _linear_choices(linear,cov=None):
    m,n=linear.out_features,linear.in_features;b=m if linear.bias is not None else 0
    _,s,_=linear_decomposition(linear,cov);e=s.square();total=max(float(e.sum()),1e-30)
    out=[Choice(None,m*n+b,0.)]
    for r in range(2,min(m,n)+1):
        cost=r*(m+n)+b
        if cost<m*n+b:out.append(Choice(r,cost,float(e[r:].sum())/total))
    return out


def _subvalue(attn):
    d=attn.d;v=nn.Linear(d,d,dtype=attn.qkv.weight.dtype,device=attn.qkv.weight.device)
    with torch.no_grad():v.weight.copy_(attn.qkv.weight[2*d:]);v.bias.copy_(attn.qkv.bias[2*d:])
    return v


def choices(model,method,covs=None):
    if method not in ('svd','geometry'):raise ValueError('compression method')
    groups={};dense={}
    for p in paths(model.mode):
        layer=get_module(model,p)
        if method=='geometry' and p.endswith('qkv'):
            parent=p[:-4];a=get_module(model,parent);d=a.d;h=a.heads;dh=d//h
            _,s,_,_=qk_decomposition(a,covs[p]);e=s.square();total=max(float(e.sum()),1e-30)
            # Score-tail normalized across all heads. Half QKV cost partitioned
            # into QK and V, with distinct budgets and exact bias accounting.
            groups[parent+'.qk']=[Choice(r,2*h*r*(d+1),float(e[:,r:].sum())/total) for r in range(2,dh+1)]
            dense[parent+'.qk']=2*d*(d+1)
            groups[parent+'.value']=_linear_choices(_subvalue(a),covs[p][:-1,:-1]);dense[parent+'.value']=d*(d+1)
        else:
            cov=covs[p][:-1,:-1] if method=='geometry' else None
            groups[p]=_linear_choices(layer,cov);dense[p]=sum(v.numel() for v in layer.parameters())
    return groups,dense


def allocate(model,method,savings,covs=None):
    """Exact small-time cost DP over discrete factor ranks and normalized tails."""
    if not 0<savings<1:raise ValueError('savings target')
    groups,dense=choices(model,method,covs);total=sum(p.numel() for p in model.parameters());fixed=total-sum(dense.values());budget=math.floor(total*(1-savings))-fixed
    states={0:(0.,{})}
    for name,options in groups.items():
        candidate={}
        for cost,(err,plan) in states.items():
            for option in options:
                c=cost+option.cost
                if c>budget:continue
                e=err+option.error
                if c not in candidate or e<candidate[c][0]:candidate[c]=(e,{**plan,name:option.rank})
        # Pareto discard any plan with no lower error than a cheaper plan.
        best=float('inf');states={}
        for cost in sorted(candidate):
            e,p=candidate[cost]
            if e<best-1e-15:states[cost]=(e,p);best=e
    if not states:raise ValueError('compression target infeasible')
    cost,(error,plan)=min(states.items(),key=lambda z:(z[1][0],z[0]));return {'method':method,'requested_savings':savings,'original_parameters':total,'planned_parameters':fixed+cost,'normalized_tail_objective':error,'ranks':plan}


def apply_plan(model,plan,covs=None,initialize=True):
    method=plan['method'];ranks=plan['ranks'];covs=covs or {}
    if method=='geometry':
        for b in ('block1','block2'):
            name=b+'.attn';source=get_module(model,name)
            out=GeometricQKAttention(source,ranks[name+'.qk'],ranks[name+'.value'],ranks[name+'.out'],covs.get(name+'.qkv'),covs[name+'.out'][:-1,:-1] if name+'.out' in covs else None,initialize)
            set_module(model,name,out)
    for p in paths(model.mode):
        if method=='geometry' and '.attn.' in p:continue
        co=covs[p][:-1,:-1] if method=='geometry' and p in covs else None
        set_module(model,p,linear_factor(get_module(model,p),ranks[p],co,initialize))
    if sum(p.numel() for p in model.parameters())!=plan['planned_parameters']:raise RuntimeError('compression parameter ledger mismatch')
    return model
