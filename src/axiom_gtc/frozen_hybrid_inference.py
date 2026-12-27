"""Frozen CPU causal model inference, with certified quantum readout specialization.
No training or PyTorch required; this is the exact supported two-block character model.
"""
import numpy as np
import math,time,statistics
from pathlib import Path
try:from scipy.special import erf
except ImportError:erf=np.vectorize(math.erf,otypes=[float])
from .frozen_pauli_readout import FrozenReadout,NativeFrozenReadout
from .native_qfeat8 import NativeQuantumFeatures
from .quantum_next_token import QuantumFeatures
def gelu(x):return x*.5*(1+erf(x/np.sqrt(2)))
class FrozenCausalModel:
    def __init__(self,path,route):
        self.path=Path(path)
        with np.load(path,allow_pickle=False) as archive:self.w=dict(archive)
        self.route=route;self.hybrid='block2.ffn.circuit.theta' in self.w
        if route not in ('native','compiled','compiled-native','statevector','classical') or (self.hybrid and route=='classical'):raise ValueError('route domain')
        if not all(np.isfinite(a).all() for a in self.w.values()):raise ValueError('nonfinite weights')
        if self.hybrid:
            self.theta=self.w['block2.ffn.circuit.theta'];self.sparse='block2.ffn.qout.weight' in self.w;self.proj=self.w['block2.ffn.qout.weight' if self.sparse else 'block2.ffn.output.weight'];self.native=NativeQuantumFeatures();self.compiled=None
            try:self.native.features(np.zeros((1,8)),self.theta)
            except (RuntimeError,OSError):self.native=QuantumFeatures()
            if route.startswith('compiled'):self.compiled=(NativeFrozenReadout if route=='compiled-native' else FrozenReadout)(self.theta,self.proj)
            if route.startswith('compiled'):
                # Explicit numerical admission in addition to exact symbolic formula; full replay verifies all actual token positions.
                x=np.random.default_rng(3492).uniform(-1,1,(128,8));a=self.compiled(x);b=self.native.features(x,self.theta)@self.proj.T
                err=float(np.max(abs(a-b)));self.admission_error=err
                if err>1e-10:raise ValueError('compiled readout mismatch')
        elif route!='classical':raise ValueError('classical checkpoint route mismatch')
    def lin(self,x,k):return x@self.w[k+'.weight'].T+self.w[k+'.bias']
    def norm(self,x,k):return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*self.w[k+'.weight']+self.w[k+'.bias']
    def attention(self,x,k):
        b,t,d=x.shape;q,k0,v=self.lin(x,k+'.qkv').reshape(b,t,3,4,8).transpose(2,0,3,1,4)
        z=q@k0.swapaxes(-1,-2)/np.sqrt(8);z=np.where(np.tri(t,dtype=bool),z,-np.inf);z=np.exp(z-z.max(-1,keepdims=True));z/=z.sum(-1,keepdims=True)
        return self.lin((z@v).transpose(0,2,1,3).reshape(b,t,d),k+'.out')
    def __call__(self,tokens):
        tokens=np.asarray(tokens)
        if tokens.ndim!=2 or not 1<=tokens.shape[0]<=1024 or not 1<=tokens.shape[1]<=len(self.w['position.weight']) or not np.issubdtype(tokens.dtype,np.integer) or np.any(tokens<0) or np.any(tokens>=len(self.w['token.weight'])):raise ValueError('token domain')
        t=tokens.shape[1];x=self.w['token.weight'][tokens]+self.w['position.weight'][:t]
        for block in ('block1','block2'):
            x=x+self.attention(self.norm(x,block+'.norm1'),block+'.attn');z=self.norm(x,block+'.norm2')
            if self.hybrid and block=='block2':
                raw=self.lin(z,block+'.ffn.input')
                u=np.tanh(raw[:,::4,:] if self.sparse else raw).reshape(-1,8)
                if self.route.startswith('compiled'):v=np.concatenate([self.compiled(u[i:i+1024]) for i in range(0,len(u),1024)])
                elif self.route=='native':v=np.concatenate([self.native.features(u[i:i+1024],self.theta) for i in range(0,len(u),1024)])@self.proj.T
                elif self.route=='statevector':v=np.concatenate([QuantumFeatures().features(u[i:i+1024],self.theta) for i in range(0,len(u),1024)])@self.proj.T
                else:raise ValueError('route')
                if self.sparse:
                    b,t,_=raw.shape;f=(v+self.w['block2.ffn.qout.bias']).reshape(b,-1,8);y=self.lin(gelu(raw)+f[:,np.arange(t)//4,:],block+'.ffn.output')
                else:y=(v+self.w['block2.ffn.output.bias']).reshape(x.shape)
            else:y=self.lin(gelu(self.lin(z,block+'.ffn.0')),block+'.ffn.2')
            x=x+y
        return self.lin(self.norm(x,'norm'),'head')


def select_frozen_model(path,*,batch=16,context=24,minimum_speedup=1.10,seed=11091,calibration_tokens=None):
    """Calibrate the whole model on unlabelled contexts, never target labels.
    If a separate validation panel is supplied, use it for all candidate routes.
    Complete logits must agree and measured improvement must exceed the guard.
    """
    if type(batch)!=int or not 1<=batch<=64 or type(context)!=int or not 1<=context<=64 or type(minimum_speedup) not in (int,float) or not 1<=minimum_speedup<=100:raise ValueError('calibration domain')
    routes={'native':FrozenCausalModel(path,'native'),'compiled':FrozenCausalModel(path,'compiled')}
    try:routes['compiled-native']=FrozenCausalModel(path,'compiled-native')
    except (OSError,RuntimeError):pass
    rng=np.random.default_rng(seed);vocab=len(routes['native'].w['token.weight'])
    if calibration_tokens is None:
        samples=[rng.integers(vocab,size=(batch,context)) for _ in range(9)];passes=1
    else:
        v=np.asarray(calibration_tokens)
        if v.ndim!=2 or v.shape[1]!=context or not 1<=len(v)<=2048:raise ValueError('calibration panel')
        samples=[v[i:i+batch] for i in range(0,len(v),batch)];passes=3
    refs=[routes['native'](x) for x in samples];errors={k:0. for k in routes};times={k:[] for k in routes}
    if calibration_tokens is None:
        for i,(x,ref) in enumerate(zip(samples,refs)):
            for k in (list(routes) if i%2==0 else list(reversed(routes))):
                if errors[k]>1e-10:continue
                start=time.perf_counter();out=routes[k](x);times[k].append(time.perf_counter()-start)
                errors[k]=max(errors[k],float(np.max(abs(out-ref))))
    else:
        for i in range(passes):
            for k in (list(routes) if i%2==0 else list(reversed(routes))):
                elapsed=0.
                if errors[k]>1e-10:continue
                for x,ref in zip(samples,refs):
                    start=time.perf_counter();out=routes[k](x);elapsed+=time.perf_counter()-start
                    errors[k]=max(errors[k],float(np.max(abs(out-ref))))
                times[k].append(elapsed)
    med={k:statistics.median(v) for k,v in times.items() if v};admitted=[k for k in med if errors[k]<=1e-10 and med['native']>=minimum_speedup*med[k]]
    selected=min(admitted,key=med.get) if admitted else 'native'
    return routes[selected],{'route':selected,'errors':errors,'median_seconds':med,'calibration_seed':seed,'calibration_batch':batch,'context':context,'min_speedup':minimum_speedup,'calibration_panel':'unlabelled separate validation' if calibration_tokens is not None else 'synthetic random contexts','calibration_contexts':sum(len(v) for v in samples)}
