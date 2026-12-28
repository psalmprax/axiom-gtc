"""Portable full-model analytic backprop for the pinned two-block Transformer.

No PyTorch required. All trainable tensors, including shared quantum input
and phase angles, are updated. Supports exact feature VJP and matched GELU.
"""
import numpy as np
from scipy.special import erf
from math import sqrt,pi

class AnalyticTransformer:
    def __init__(self,weights,engine=None):
        self.w={k:np.array(v,dtype=np.float64,copy=True) for k,v in weights.items()};self.engine=engine
        if not all(np.isfinite(v).all() for v in self.w.values()):raise ValueError('nonfinite weights')
    def linear(self,x,k):
        return x@self.w[k+'.weight'].T+self.w[k+'.bias']
    def norm(self,x,k):
        mean=x.mean(-1,keepdims=True);q=x-mean;inv=1/np.sqrt((q*q).mean(-1,keepdims=True)+1e-5);n=q*inv
        return n*self.w[k+'.weight']+self.w[k+'.bias'],(n,inv)
    def forward(self,tokens,training=False):
        tokens=np.asarray(tokens,dtype=np.int64)
        if tokens.ndim!=2 or not 1<=tokens.shape[1]<=len(self.w['position.weight']) or np.any(tokens<0) or np.any(tokens>=len(self.w['token.weight'])):raise ValueError('token domain')
        b,t=tokens.shape;causal=np.tri(t,dtype=bool);x=self.w['token.weight'][tokens]+self.w['position.weight'][:t];caches=[]
        for block in ('block1','block2'):
            n,c1=self.norm(x,block+'.norm1');qkv=self.linear(n,block+'.attn.qkv');q,k,v=qkv.reshape(b,t,3,4,8).transpose(2,0,3,1,4)
            scores=q@k.swapaxes(-1,-2)/sqrt(8);scores=np.where(causal,scores,-np.inf);s=np.exp(scores-scores.max(-1,keepdims=True));s/=s.sum(-1,keepdims=True)
            a=(s@v).transpose(0,2,1,3).reshape(b,t,32);x=x+self.linear(a,block+'.attn.out')
            z,c2=self.norm(x,block+'.norm2')
            if block=='block2' and self.engine is not None:
                h=np.tanh(self.linear(z,block+'.ffn.input')).reshape(-1,8)
                if block+'.ffn.coherence' in self.w:f=self.engine.features_with_parameters(h,self.w[block+'.ffn.circuit.theta'],self.w[block+'.ffn.coherence'])
                else:f=self.engine.features(h,self.w[block+'.ffn.circuit.theta'])
                extra=None
                if block+'.ffn.residual.weight' in self.w:
                    pre=self.linear(h,block+'.ffn.residual');r=pre*.5*(1+erf(pre/sqrt(2)));extra=(pre,f.shape[1]);f=np.concatenate((f,r),axis=1)
                f=f.reshape(b,t,-1);y=self.linear(f,block+'.ffn.output')
                fc=('quantum',z,h,f,extra)
            else:
                h=self.linear(z,block+'.ffn.0');f=h*.5*(1+erf(h/sqrt(2)));y=self.linear(f,block+'.ffn.2')
                fc=('gelu',z,h,f)
            x=x+y
            if training:caches.append((block,n,c1,q,k,v,s,a,c2,fc))
        n,cn=self.norm(x,'norm');log=self.linear(n,'head')
        return (log,(tokens,caches,n,cn)) if training else log
    def loss_grad(self,tokens,labels,mask):
        logits,cache=self.forward(tokens,True);tokens,caches,n,cn=cache
        b,t=labels.shape;labels=np.asarray(labels,int);mask=np.asarray(mask,bool);count=int(mask.sum())
        if not count:raise ValueError('empty training targets')
        l=logits-logits.max(-1,keepdims=True);p=np.exp(l);s=p.sum(-1,keepdims=True)
        loss=float((np.log(s[...,0])-np.take_along_axis(l,labels[...,None],-1)[...,0])[mask].mean())
        d=p/s;d[np.arange(b)[:,None],np.arange(t)[None,:],labels]-=1;d*=mask[...,None]/count;g={}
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
        return loss,g

class AdamW:
    def __init__(self,weights):self.m={k:np.zeros_like(v) for k,v in weights.items()};self.v={k:np.zeros_like(v) for k,v in weights.items()};self.step=0
    def update(self,w,g,lr,decay=.01,clip=1.):
        self.step+=1;i=self.step;norm=sqrt(sum(float((v*v).sum()) for v in g.values()));scale=min(1.,clip/max(norm,1e-30))
        for k,x in w.items():
            d=g[k]*scale;self.m[k]=.9*self.m[k]+.1*d;self.v[k]=.999*self.v[k]+.001*d*d
            x-=lr*(self.m[k]/(1-.9**i)/(np.sqrt(self.v[k]/(1-.999**i))+1.e-8)+decay*x)
        return norm
