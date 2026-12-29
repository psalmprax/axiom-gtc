"""Reverse-mode of exact learned-DAG elimination for verified word labels."""
import itertools
import numpy as np
from scipy.special import erf
from math import sqrt,pi
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from axiom_gtc.r38_dependency_geometry import OPS,descendants,_value

WORDS=np.array(list(itertools.product((0,1),repeat=3)),dtype=float)
def probability_kernel(logits):
    z=np.asarray(logits,dtype=float).reshape(6,8,8,3)
    q=1/(1+np.exp(-np.clip(z,-40,40)))
    p=np.prod(np.where(WORDS[None,None,None,:,:],q[:,:,:,None,:],1-q[:,:,:,None,:]),axis=-1)
    return q,p
def kernel_vjp(q,p,g):
    return np.einsum('oabv,oabv,oabvj->oabj',g,p,WORDS[None,None,None,:,:]-q[:,:,:,None,:],optimize=True)

def dag_nll_gradient(e,xs,true,kernel,cap=32768):
    """Exact reverse sum-product on the same latent DAG as R38.

    Returns sum of word NLL, its conditional kernel cotangent, and root
    probabilities. No hidden exact operations enter inference.
    """
    xs=np.asarray(xs,dtype=np.int64);true=np.asarray(true,dtype=np.int64);B=len(xs)
    grad=np.zeros_like(kernel)
    if e[0] not in OPS:
        p=np.eye(8)[_value(e,xs)]
        if np.any(p[np.arange(B),true]==0):raise ValueError('incorrect leaf label')
        return 0.,grad,p
    nodes=[x for x in descendants(e) if x[0] in OPS];ids={x:i for i,x in enumerate(nodes)}
    vals=[];scopes=[];tape=[];initial=[]
    def add(s,v):
        i=len(vals);vals.append(v);scopes.append(s);return i
    for node in nodes:
        op,l,r=node;idx=ids[node];scope=tuple(sorted(set([ids[x] for x in (l,r) if x in ids]+[idx])))
        if 8**len(scope)>cap:raise OverflowError('factor cap')
        nd=len(scope)
        def ind(x):
            if x in ids:
                shape=[1]*(nd+1);shape[scope.index(ids[x])+1]=8;return np.arange(8).reshape(shape)
            return _value(x,xs).reshape((B,)+(1,)*nd)
        indices=(ind(l),ind(r),ind(node));kidx=OPS.index(op);p=np.broadcast_to(kernel[kidx][indices],(B,)+(8,)*nd)
        i=add(scope,p);initial.append((i,kidx,indices))
    active=list(range(len(initial)));root=ids[e];pending=set(ids.values())-{root}
    def union(group):return tuple(sorted(set().union(*(scopes[i] for i in group))))
    def join(group):
        s=union(group)
        if 8**len(s)>cap:raise OverflowError('factor cap')
        out=np.ones((B,)+(8,)*len(s));shapes=[]
        for i in group:
            shape=[B]+[8 if j in scopes[i] else 1 for j in s];shapes.append(shape);out*=vals[i].reshape(shape)
        j=add(s,out);tape.append(('mul',j,tuple(group),tuple(shapes)));return j
    while pending:
        i=min(pending,key=lambda i:(len(union([j for j in active if i in scopes[j]])),i))
        group=[j for j in active if i in scopes[j]];active=[j for j in active if i not in scopes[j]]
        j=join(group);axis=scopes[j].index(i)+1
        z=add(tuple(k for k in scopes[j] if k!=i),vals[j].sum(axis));tape.append(('sum',z,j,axis));active.append(z);pending.remove(i)
    j=join(active);p=vals[j];assert scopes[j]==(root,) and np.max(np.abs(p.sum(1)-1))<1e-10
    selected=p[np.arange(B),true]
    if np.min(selected)<=0:raise FloatingPointError('zero proved-word probability')
    loss=float(-np.log(selected).sum());cot={j:np.zeros_like(p)};cot[j][np.arange(B),true]=-1/selected
    def accum(i,g):
        if i in cot:cot[i]+=g
        else:cot[i]=np.array(g,copy=True)
    for op,j,arg,extra in reversed(tape):
        g=cot.pop(j)
        if op=='sum':
            accum(arg,np.broadcast_to(np.expand_dims(g,extra),vals[arg].shape));continue
        group=arg;shapes=extra
        # Product derivative via prefix/suffix rather than division by a factor.
        for pos,i in enumerate(group):
            gi=g.copy()
            for h,k in enumerate(group):
                if h!=pos:gi*=vals[k].reshape(shapes[h])
            axes=tuple(a for a,d in enumerate(shapes[pos]) if a and d==1)
            if axes:gi=gi.sum(axis=axes,keepdims=True)
            accum(i,gi.reshape(vals[i].shape))
    for j,kidx,inds in initial:
        g=cot[j];idx=tuple(np.broadcast_to(i,g.shape) for i in inds)
        np.add.at(grad[kidx],idx,g)
    return loss,grad,p


class ProofVJPTransformer(AnalyticTransformer):
    """Opt-in R40 exact logit cotangent; historic R33 class remains byte exact."""
    def backprop_logits(self,cache,d):
        """Exact full-model VJP for an externally supplied logit cotangent."""
        tokens,caches,n,cn=cache;b,t=tokens.shape;d=np.asarray(d,dtype=float)
        if d.shape!=(b,t,self.w['head.bias'].size) or not np.isfinite(d).all():raise ValueError('logit cotangent contract')
        g={}
        def lin_back(d,x,k):
            a=d.reshape(-1,d.shape[-1]);z=x.reshape(-1,x.shape[-1]);g[k+'.weight']=a.T@z;g[k+'.bias']=a.sum(0);return d@self.w[k+'.weight']
        def norm_back(d,c,k):
            n,inv=c;a=d.reshape(-1,d.shape[-1]);z=n.reshape(-1,n.shape[-1]);g[k+'.weight']=(a*z).sum(0);g[k+'.bias']=a.sum(0);v=d*self.w[k+'.weight'];return inv*(v-v.mean(-1,keepdims=True)-n*(v*n).mean(-1,keepdims=True))
        d=norm_back(lin_back(d,n,'head'),cn,'norm')
        for block,n,c1,q,k,v,s,a,c2,fc in reversed(caches):
            typ,z,h,f=fc[:4]
            if typ=='quantum':
                df=lin_back(d,f,block+'.ffn.output').reshape(-1,f.shape[-1]);extra=fc[4]
                extra_dh=0.
                if extra is not None:
                    pre,k0=extra;dpre=df[:,k0:]*(.5*(1+erf(pre/sqrt(2)))+pre*np.exp(-pre*pre/2)/sqrt(2*pi));extra_dh=lin_back(dpre,h,block+'.ffn.residual');df=df[:,:k0]
                if block+'.ffn.coherence' in self.w:
                    dh,dt,dg=self.engine.gradient_with_parameters(h,self.w[block+'.ffn.circuit.theta'],self.w[block+'.ffn.coherence'],df);g[block+'.ffn.coherence']=dg
                else:dh,dt=self.engine.joint_gradient(h,self.w[block+'.ffn.circuit.theta'],df)
                dh=dh+extra_dh;g[block+'.ffn.circuit.theta']=dt
                du=(dh*(1-h*h)).reshape(b,t,8);dz=lin_back(du,z,block+'.ffn.input')
            else:
                df=lin_back(d,f,block+'.ffn.2');dh=df*(.5*(1+erf(h/sqrt(2)))+h*np.exp(-h*h/2)/sqrt(2*pi));dz=lin_back(dh,z,block+'.ffn.0')
            d=d+norm_back(dz,c2,block+'.norm2')
            da=lin_back(d,a,block+'.attn.out').reshape(b,t,4,8).transpose(0,2,1,3)
            ds=da@v.swapaxes(-1,-2);dv=s.swapaxes(-1,-2)@da
            dr=s*(ds-(ds*s).sum(-1,keepdims=True))/sqrt(8);dq=dr@k;dk=dr.swapaxes(-1,-2)@q
            dqkv=np.stack((dq,dk,dv),axis=0).transpose(1,3,0,2,4).reshape(b,t,96)
            dn=lin_back(dqkv,n,block+'.attn.qkv');d=d+norm_back(dn,c1,block+'.norm1')
        g['token.weight']=np.zeros_like(self.w['token.weight']);np.add.at(g['token.weight'],tokens,d)
        g['position.weight']=np.zeros_like(self.w['position.weight']);g['position.weight'][:t]=d.sum(0)
        if set(g)!=set(self.w) or any(v.shape!=self.w[k].shape or not np.isfinite(v).all() for k,v in g.items()):raise ArithmeticError('gradient contract')
        return g
