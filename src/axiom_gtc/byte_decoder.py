"""Small fully trainable causal transformer with dense and packed CPU decode."""
import numpy as np
from .half_decode import HalfDecode


def softmax(x):
    p=np.exp(x-x.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def norm(x):
    return x/np.sqrt((x*x).mean(axis=-1,keepdims=True)+1e-5)


def dnorm(x,grad):
    inv=1/np.sqrt((x*x).mean(axis=-1,keepdims=True)+1e-5)
    return inv*(grad-x*(x*grad).mean(axis=-1,keepdims=True)*inv**2)


def shapes(width,context,layers):
    if (type(width) is not int or width%4 or not 4<=width<=2048 or
            type(context) is not int or not 2<=context<=4096 or
            type(layers) is not int or not 1<=layers<=24):
        raise ValueError('invalid model dimensions')
    s={'tokens':(256,width),'positions':(context,width),'head':(256,width)}
    for i in range(layers):
        s.update({f'qkv{i}':(3*width,width),f'out{i}':(width,width),
                  f'up{i}':(2*width,width),f'down{i}':(width,2*width)})
    return s


def initialize(seed,width=64,context=48,layers=2):
    g=np.random.default_rng(seed)
    return {k:g.standard_normal(s,dtype=np.float32)*np.float32(
            .08 if k in ('tokens','positions') else .45/s[1]**.5)
            for k,s in shapes(width,context,layers).items()}


def validate(w):
    d=w['tokens'].shape[1]
    n=len(w['positions'])
    depth=(len(w)-3)//4
    expected=shapes(d,n,depth)
    if set(expected)!=set(w) or any(x.shape!=expected[k] or x.dtype!=np.float32 or
           not x.flags.c_contiguous or not np.isfinite(x).all() for k,x in w.items()):
        raise ValueError('invalid checkpoint')
    return d,n,depth


def loss_grad(w,tokens):
    """Teacher-forced next-byte cross entropy and gradients for every tensor."""
    d,n,depth=validate(w)
    if (tokens.ndim!=2 or tokens.dtype.kind not in 'iu' or not len(tokens)
            or not 2<=tokens.shape[1]<=n+1 or tokens.min()<0 or tokens.max()>255):
        raise ValueError('invalid byte batch')
    x,y=tokens[:,:-1],tokens[:,1:]
    batch,length=x.shape
    h=w['tokens'][x]+w['positions'][:length]
    forbidden=np.triu(np.ones((length,length),bool),1)
    scale=np.float32((d//4)**-.5)
    records=[]
    def split(t):
        return t.reshape(batch,length,4,d//4).transpose(0,2,1,3)
    def join(t):
        return t.transpose(0,2,1,3).reshape(batch,length,d)
    def transpose(t):
        return t.swapaxes(-1,-2)
    for i in range(depth):
        z=norm(h)
        q,k,v=map(split,np.split(z@w[f'qkv{i}'].T,3,axis=-1))
        att=softmax(np.where(forbidden,-np.inf,(q@transpose(k))*scale))
        a=join(att@v)
        residual=h+a@w[f'out{i}'].T
        u=norm(residual)
        hidden=np.tanh(u@w[f'up{i}'].T)
        records.append((h,z,q,k,v,att,a,residual,u,hidden))
        h=residual+hidden@w[f'down{i}'].T
    last=norm(h)
    logits=last@w['head'].T
    flat=logits.reshape(-1,256)
    ids=np.arange(len(flat)),y.ravel()
    p=softmax(flat)
    loss=float(-np.log(p[ids]).mean())
    p[ids]-=1
    grad={}
    def back(name,inp,dy):
        grad[name]=dy.reshape(-1,dy.shape[-1]).T@inp.reshape(-1,inp.shape[-1])
        return dy@w[name]
    dh=dnorm(h,back('head',last,p.reshape(logits.shape)/len(flat)))
    for i in reversed(range(depth)):
        h,z,q,k,v,att,a,residual,u,hidden=records[i]
        df=back(f'down{i}',hidden,dh)*(1-hidden**2)
        dr=dh+dnorm(residual,back(f'up{i}',u,df))
        da=split(back(f'out{i}',a,dr))
        dv=transpose(att)@da
        dt=da@transpose(v)
        ds=scale*att*(dt-(dt*att).sum(axis=-1,keepdims=True))
        dq=ds@k
        dk=transpose(ds)@q
        dz=back(f'qkv{i}',z,np.concatenate(list(map(join,(dq,dk,dv))),axis=-1))
        dh=dr+dnorm(h,dz)
    grad['tokens']=np.zeros_like(w['tokens'])
    np.add.at(grad['tokens'],x,dh)
    grad['positions']=np.zeros_like(w['positions'])
    grad['positions'][:length]=dh.sum(axis=0)
    return loss,grad,logits


def pretrain(data,*,steps=400,seed=814,width=64,context=48,layers=2,batch=12,learning_rate=.002):
    if type(learning_rate) not in (int,float) or not 0 < learning_rate <= 1:
        raise ValueError('invalid learning rate')
    if (not isinstance(data,bytes) or len(data)<=context or type(steps) is not int
            or steps<1 or type(batch) is not int or batch<1):
        raise ValueError('invalid training data')
    w=initialize(seed,width,context,layers)
    source=np.frombuffer(data,dtype=np.uint8)
    g=np.random.default_rng(seed+1)
    m,v=({k:np.zeros_like(x) for k,x in w.items()} for _ in range(2))
    losses=[]
    for step in range(1,steps+1):
        rows=g.integers(len(source)-context,size=batch)[:,None]+np.arange(context+1)
        loss,grads,_=loss_grad(w,source[rows])
        losses.append(loss)
        for k,dx in grads.items():
            m[k]=.9*m[k]+.1*dx
            v[k]=.999*v[k]+.001*dx**2
            w[k]-=learning_rate*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    validate(w)
    return w,losses


class Decoder:
    """One decode session owns independent per-layer KV state."""
    def __init__(self,w,*,packed=False):
        self.d,self.context,self.depth=validate(w)
        if packed and any(np.abs(a).max()>65504 for a in w.values()):
            raise ValueError('outside FP16 range')
        self.packed=packed
        self.weights={}
        for k,x in w.items():
            if k in ('tokens','positions'):
                self.weights[k]=x.astype(np.float16 if packed else np.float32)
            else:
                self.weights[k]=HalfDecode(x) if packed else x.copy()
        self.kv=np.empty((self.depth,2,self.context,4,self.d//4),dtype=np.float32)
        self.pos=0

    @property
    def weight_bytes(self):
        return sum(x.nbytes for x in self.weights.values())

    def reset(self):
        self.pos=0

    def step(self,token):
        if type(token) is not int or not 0<=token<=255 or self.pos>=self.context:
            raise ValueError('invalid token or full context')
        def project(name,x):
            w=self.weights[name]
            return w(x) if self.packed else w@x
        x=self.weights['tokens'][token].astype('f')+self.weights['positions'][self.pos].astype('f')
        for i in range(self.depth):
            q,k,v=project(f'qkv{i}',norm(x)).reshape(3,4,-1)
            keys,values=self.kv[i]
            keys[self.pos]=k
            values[self.pos]=v
            scores=np.einsum('hd,thd->ht',q,keys[:self.pos+1])*np.float32((self.d//4)**-.5)
            a=np.einsum('ht,thd->hd',softmax(scores),values[:self.pos+1]).reshape(-1)
            x=x+project(f'out{i}',a)
            x=x+project(f'down{i}',np.tanh(project(f'up{i}',norm(x))))
        logits=project('head',norm(x))
        if not np.isfinite(logits).all():
            raise ArithmeticError('nonfinite logits')
        self.pos+=1
        return logits
