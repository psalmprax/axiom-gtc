"""Opt-in native exact triangular attention and two-pass norm for R6 models.

Only the already-double-precision operations of the historical NumPy model
are substituted. First-layer FP32 computation is left unchanged, preventing
a precision change from masquerading as a performance result.
"""
import ctypes as C
from pathlib import Path
import numpy as np
from .frozen_hybrid_inference import FrozenCausalModel

class CausalFusionR32(FrozenCausalModel):
    def __init__(self,path,library,*,vector=False):
        with np.load(path,allow_pickle=False) as archive:self.w=dict(archive)
        self._lib=C.CDLL(str(Path(library).resolve()))
        self._norm=getattr(self._lib,'axiom_norm32_v' if vector else 'axiom_norm32');self._norm.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p];self._norm.restype=C.c_int
        self._attention=getattr(self._lib,'axiom_causal_attention_v' if vector else 'axiom_causal_attention');self._attention.argtypes=[C.c_size_t,C.c_size_t,C.c_void_p,C.c_void_p];self._attention.restype=C.c_int
        self._softmax=getattr(self._lib,'axiom_causal_softmax_values_v' if vector else 'axiom_causal_softmax_values');self._softmax.argtypes=[C.c_size_t,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p];self._softmax.restype=C.c_int
        self._norm_weights={}
        for k in ('block1.norm1','block1.norm2','block2.norm1','block2.norm2','norm'):
            self._norm_weights[k]=(np.ascontiguousarray(self.w[k+'.weight'],dtype=float),np.ascontiguousarray(self.w[k+'.bias'],dtype=float))
    def norm(self,x,k):
        if x.dtype!=np.float64 or x.shape[-1]!=32 or x.size//32>32768 or k not in self._norm_weights:return super().norm(x,k)
        x=np.ascontiguousarray(x);out=np.empty_like(x);w,b=self._norm_weights[k]
        if self._norm(x.size//32,x.ctypes.data,w.ctypes.data,b.ctypes.data,out.ctypes.data):raise RuntimeError('native norm rejected')
        return out
    def attention(self,x,k):
        b,t,d=x.shape
        # The historical FP32 qk product remains unmodified.
        if x.dtype not in (np.float32,np.float64) or d!=32 or t>128:return super().attention(x,k)
        qkv=np.ascontiguousarray(self.lin(x,k+'.qkv'))
        if qkv.dtype==np.float32:
            # Preserve NumPy's original FP32 matrix multiplication. The
            # historical division promotes to FP64, where fusion is safe.
            q,key,v=qkv.reshape(b,t,3,4,8).transpose(2,0,3,1,4)
            scores=np.ascontiguousarray(q@key.swapaxes(-1,-2)/np.sqrt(8),dtype=float)
            values=np.ascontiguousarray(v,dtype=float);out=np.empty((b,t,32),dtype=float)
            if self._softmax(b,t,scores.ctypes.data,values.ctypes.data,out.ctypes.data):raise RuntimeError('native softmax rejected')
        else:
            out=np.empty_like(x)
            if self._attention(b,t,qkv.ctypes.data,out.ctypes.data):raise RuntimeError('native attention rejected')
        return self.lin(out,k+'.out')

class R32ContinuumCausalModel:
    """Actual frozen R6 character model using a certified optional R32 route.

    Explicit selectable route; does not replace the pinned trained model or
    make a timing guarantee on a different CPU. CPU ISA fallbacks are in C.
    """
    def __init__(self,path,mode,phase_library,*,route='factor_avx512',fusion_library=None,fusion='none',legacy_library=None):
        from .continuum_phase_features import ContinuumPhaseFeatures,WideContinuumPhaseFeatures
        from .continuum_phase_dag import PhaseProductDAG
        from .factored_phase_graph_r32 import NativeFactoredPhase
        if mode not in ('phase','wide-phase') or fusion not in ('none','scalar','vector'):raise ValueError('model route')
        self.engine=(ContinuumPhaseFeatures if mode=='phase' else WideContinuumPhaseFeatures)()
        if fusion=='none':
            self.model=FrozenCausalModel.__new__(FrozenCausalModel)
            with np.load(path,allow_pickle=False) as a:self.model.w=dict(a)
        else:
            if fusion_library is None:raise ValueError('fusion library needed')
            self.model=CausalFusionR32(path,fusion_library,vector=fusion=='vector')
        w=self.model.w
        expected={'block2.ffn.input.weight':(8,32),'block2.ffn.input.bias':(8,),'block2.ffn.circuit.theta':(16,),'block2.ffn.output.weight':(32,23),'block2.ffn.output.bias':(32,)}
        if any(k not in w or w[k].shape!=shape for k,shape in expected.items()) or not all(np.isfinite(v).all() for v in w.values()):raise ValueError('R6 checkpoint shape/nonfinite')
        self.theta=w['block2.ffn.circuit.theta']
        if route=='legacy':
            self.plan=PhaseProductDAG(self.engine.plan,legacy_library)
        else:
            allowed={k+s for k in ('factor','baseline','search') for s in ('','_avx2','_avx512')}
            if route not in allowed:raise ValueError('phase route')
            bits=route.split('_',1);name=f'phase_{bits[0]}_{self.engine.plan.n}'+('_'+bits[1] if len(bits)>1 else '')
            self.plan=NativeFactoredPhase(self.engine.plan,phase_library,name,baseline=bits[0]=='baseline',searched=bits[0]=='search')
    def forward_with_angles(self,tokens):
        from .continuum_causal_head import frozen_trunk,final_logits
        x,z=frozen_trunk(self.model,tokens)
        hidden=np.tanh(self.model.lin(z,'block2.ffn.input')).reshape(-1,8)
        angles=[];features=[]
        for i in range(0,len(hidden),1024):
            aa=self.engine.angles(hidden[i:i+1024],self.theta);angles.append(aa);features.append(self.plan.evaluate(aa))
        f=np.concatenate(features);v=self.model.lin(f,'block2.ffn.output').reshape(x.shape)
        return final_logits(self.model,x+v),np.concatenate(angles)
    def __call__(self,tokens):return self.forward_with_angles(tokens)[0]
