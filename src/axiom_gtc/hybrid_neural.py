"""Optional PyTorch/native hybrid execution with bounded, verified plans."""
from threading import RLock
import random
import statistics
import time


def _torch_mm(x, wt):
    import torch
    # Internal optimized operator when available; public exact fallback.
    op = getattr(torch, '_int_mm', None)
    return op(x, wt) if op is not None else x.int() @ wt.int()


def _inputs(x, n, o):
    import torch
    if not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.int8 or x.ndim != 2 or x.shape[1] != n or not x.shape[0]:
        raise ValueError('require nonempty CPU int8 matrices')
    if max(x.numel(), x.shape[0]*o) > 10000000 or x.shape[0]*n*o > 200000000:
        raise ValueError('hybrid logical work budget')
    return x.contiguous()


def _signed_rows(w):
    """W = signed row-gather(U), exact on INT4 values including -8."""
    import numpy as np
    a = w.copy()
    first = np.argmax(a != 0, axis=1)
    flip = (a[np.arange(len(a)), first] < 0) & ~np.any(a == -8, axis=1)
    a[flip] = -a[flip]
    u, ids = np.unique(a, axis=0, return_inverse=True)
    ids = ids.reshape(-1).astype(np.int64)
    signs = np.where(flip, -1, 1).astype(np.int64)
    if not np.array_equal(u[ids] * signs[:, None], w):
        raise ArithmeticError('signed-row certificate failed')
    return u, ids, signs


class _Route:
    def __init__(self, kind, w, library, ids=None, signs=None):
        import torch
        from .neural_backend import NeuralCPU, pack_int4
        from .neural_parity import Packed4
        from .prepared_neural import PreparedLinear
        n, o = w.shape[1], w.shape[0]
        self.name = ('signed-' if ids is not None else '') + kind
        self.ids = None if ids is None else torch.from_numpy(ids.copy())
        self.signs = None if signs is None or (signs == 1).all() else torch.from_numpy(signs.copy())
        extra = (0 if self.ids is None else self.ids.numel()*8) + (0 if self.signs is None else self.signs.numel()*8)
        self.native = None
        self.gather = None
        if self.ids is not None and library is not None:
            import ctypes as C
            lib=C.CDLL(str(library));self.gather=getattr(lib,'gtc_neural_signed_gather_i64',None)
            if self.gather is not None:
                self.gather.argtypes=[C.c_void_p]*4+[C.c_size_t]*5;self.gather.restype=C.c_int
        if kind == 'torch':
            self.wt = torch.from_numpy(w.T.copy())
            self.sums = self.wt.sum(dim=0, dtype=torch.int64)
            self.bytes = self.wt.numel() + self.sums.numel()*8 + extra
        else:
            packed = pack_int4(w)
            self.native = Packed4(library, packed, n) if kind == 'packed' else PreparedLinear(NeuralCPU(library), packed, bits=4, in_features=n)
            self.bytes = ((o+15)//16)*(((n+3)//4)*(32 if kind == 'packed' else 64)+64)+extra
    def apply(self, x, zero):
        import torch
        if self.native is None:
            y = _torch_mm(x, self.wt).long()
            if zero: y -= zero*self.sums
        else:
            # Direct CPU tensor buffers; native validates dimensions before writes.
            from .neural_parity import Packed4
            p=self.native
            n,o=(p.n,p.o) if type(p) is Packed4 else (p._in,p._out)
            if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.int8 or x.ndim!=2 or x.shape[1]!=n or not x.is_contiguous() or not x.shape[0] or max(x.numel(),x.shape[0]*o)>10000000 or x.shape[0]*n*o>200000000 or type(zero) is not int or not -128<=zero<=127:raise ValueError('invalid native projection input')
            if type(p) is Packed4:
                y=torch.empty((x.shape[0],p.o),dtype=torch.int64,device='cpu')
                with p.lock:
                    if not p.final.alive:raise ValueError('closed plan')
                    status=p.run(p.h,x.data_ptr(),y.data_ptr(),x.shape[0],x.numel(),y.numel(),zero)
            else:
                y=torch.empty((x.shape[0],p._out),dtype=torch.int64,device='cpu')
                with p._lock:
                    if not p._finalizer.alive:raise ValueError('closed plan')
                    status=p._execute(p._h,x.data_ptr(),y.data_ptr(),x.shape[0],x.numel(),y.numel(),zero)
            if status:raise ValueError('native projection rejected')
        if self.gather is not None:
            y=y.contiguous();out=torch.empty((x.shape[0],self.ids.numel()),dtype=torch.int64,device='cpu')
            if self.gather(y.data_ptr(),self.ids.data_ptr(),None if self.signs is None else self.signs.data_ptr(),out.data_ptr(),x.shape[0],y.shape[1],out.shape[1],y.numel(),out.numel()):raise ValueError('native signed gather rejected')
            return out
        if self.ids is not None: y = y.index_select(1, self.ids)
        if self.signs is not None: y *= self.signs
        return y
    def close(self):
        if self.native is not None: self.native.close()


class HybridInt4:
    """Owns exactly one selected plan, calibrated for a fixed CPU batch shape."""
    def __init__(self, route, n, o, rows, zero, threads):
        self._route = route
        self._shape = (rows, n, o)
        self._zero = zero
        self._threads = threads
        self._lock = RLock()
        self.route = route.name
        self.storage_bytes = route.bytes
    def apply(self, x):
        import torch
        rows, n, o = self._shape
        x = _inputs(x, n, o)
        if x.shape[0] != rows or torch.get_num_threads() != self._threads:
            raise ValueError('recalibrate for new batch shape or thread count')
        with self._lock:
            if self._route is None: raise ValueError('hybrid plan closed')
            return self._route.apply(x, self._zero)
    def close(self):
        with self._lock:
            if self._route is not None:
                self._route.close()
                self._route = None
    def __enter__(self):
        with self._lock:
            if self._route is None: raise ValueError('hybrid plan closed')
        return self
    def __exit__(self, *args): self.close()
    def __reduce_ex__(self, protocol): raise TypeError('native plan cannot be copied')


def calibrate_hybrid_int4(weights, training, holdout, *, library=None, zero_point=0, rounds=5, objective='latency', include_factor=False):
    """Compare dense and certified signed-row Torch/native plans.

    Use a separate exact int64 NumPy oracle on both samples. Preparation is
    recorded separately; only the selected runtime plan survives. The
    storage objective minimizes logical payload, not physical RSS.
    """
    import numpy as np
    import torch
    if not isinstance(weights, torch.Tensor) or weights.device.type != 'cpu' or weights.dtype != torch.int8 or weights.ndim != 2 or not weights.numel() or weights.numel()>10000000 or weights.shape[1]>65536 or weights.min().item() < -8 or weights.max().item()>7:
        raise ValueError('require bounded CPU signed INT4 values in int8 storage')
    if type(zero_point) is not int or not -128<=zero_point<=127 or type(rounds) is not int or not 3<=rounds<=9 or objective not in ('latency','storage') or type(include_factor) is not bool:
        raise ValueError('invalid calibration settings')
    o,n = weights.shape
    a,b = (_inputs(t,n,o) for t in (training,holdout))
    if a.shape != b.shape or torch.equal(a,b): raise ValueError('require distinct matched samples')
    started=time.perf_counter_ns();w=weights.contiguous().numpy().copy();u,ids,signs=_signed_rows(w)
    discovery_ns=time.perf_counter_ns()-started
    routes=[];setup={};chosen=None
    try:
        for v,i,s in [(w,None,None)]+([(u,ids,signs)] if len(u)<o else []):
            kinds=['torch']
            if library is not None:
                blocks=(len(v)+15)//16;chunks=(n+3)//4
                if blocks*chunks*32<=10000000: kinds.append('packed')
                if blocks*chunks*64<=10000000: kinds.append('expanded')
            for kind in kinds:
                t=time.perf_counter_ns();r=_Route(kind,v,library,i,s);routes.append(r);setup[r.name]=time.perf_counter_ns()-t
        if include_factor and max(w.shape)<=4096 and w.size<=4000000:
            from .hybrid_factor import FactorProjection
            t=time.perf_counter_ns()
            try:f=FactorProjection(torch.from_numpy(w))
            except ValueError:pass
            else:
                if f.storage_bytes<routes[0].bytes:
                    class FactorRoute:
                        name='factor'
                        def __init__(self,plan):self.plan=plan;self.bytes=plan.storage_bytes
                        def apply(self,x,zero):return self.plan.apply(x,zero_point=zero)
                        def close(self):self.plan=None
                    routes.append(FactorRoute(f));setup['factor']=time.perf_counter_ns()-t
        rng=random.Random(631)
        def measure(x):
            ref=(x.numpy().astype(np.int64)-zero_point) @ w.astype(np.int64).T
            times={r.name:[] for r in routes}
            for r in routes:
                if not np.array_equal(r.apply(x,zero_point).numpy(),ref): raise ArithmeticError('hybrid oracle mismatch')
            for _ in range(rounds):
                order=routes.copy();rng.shuffle(order)
                for r in order:
                    t=time.perf_counter_ns();y=r.apply(x,zero_point);times[r.name].append(time.perf_counter_ns()-t)
                    if not np.array_equal(y.numpy(),ref): raise ArithmeticError('hybrid oracle mismatch')
            return {k:statistics.median(v) for k,v in times.items()}
        train,held=measure(a),measure(b)
        if objective=='storage': chosen=min(routes,key=lambda r:(r.bytes,train[r.name]))
        else:
            best=min(routes,key=lambda r:train[r.name])
            chosen=best if train[best.name]<=.9*train['torch'] and held[best.name]<=.9*held['torch'] else routes[0]
        result=HybridInt4(chosen,n,o,a.shape[0],zero_point,torch.get_num_threads())
        evidence={'route':chosen.name,'unique_rows':len(u),'shape':(a.shape[0],n,o),'objective':objective,'discovery_ns':discovery_ns,'setup_ns':setup,'train_ns':train,'holdout_ns':held,'payload_bytes':{r.name:r.bytes for r in routes}}
        return result,evidence
    except BaseException:
        chosen=None
        raise
    finally:
        for r in routes:
            if r is not chosen: r.close()


def compile_frozen_sequential(model):
    """Copy an eval-only, frozen Linear/ReLU/GELU/Identity graph.

    Exact identical-row discovery on finite weights; same-device Torch
    execution, normal floating rounding. Never tie trainable parameters.
    """
    import copy
    import torch
    nn=torch.nn
    if type(model) is not nn.Sequential or model.training or len(model)>64 or not len(model): raise ValueError('require bounded eval sequential model')
    if any(p.requires_grad for p in model.parameters()): raise ValueError('freeze model explicitly before rewriting')
    class GatherLinear(nn.Module):
        def __init__(self,u,ids,bias):
            super().__init__();self.register_buffer('weight',u);self.register_buffer('ids',ids);self.register_buffer('bias',bias)
        def forward(self,x):
            y=nn.functional.linear(x,self.weight).index_select(-1,self.ids)
            return y if self.bias is None else y+self.bias
    layers=[];report=[]
    for layer in (model,*model):
        if layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks: raise ValueError('hooks not supported by frozen compiler')
    for layer in model:
        if layer.training or type(layer) not in (nn.Linear,nn.ReLU,nn.GELU,nn.Identity): raise ValueError('unsupported graph operator')
        if type(layer) is not nn.Linear: layers.append(copy.deepcopy(layer));continue
        w=layer.weight.detach();bias=None if layer.bias is None else layer.bias.detach().clone()
        if w.numel()>10000000 or not w.numel() or not torch.isfinite(w).all().item(): raise ValueError('invalid frozen weight')
        u,ids=torch.unique(w,dim=0,return_inverse=True)
        if not torch.equal(u.index_select(0,ids),w): raise ArithmeticError('row certificate failed')
        old=w.numel()*w.element_size();new=u.numel()*u.element_size()+ids.numel()*ids.element_size()
        if new<old:
            layers.append(GatherLinear(u,ids,bias));report.append({'rows':w.shape[0],'unique':u.shape[0],'old_bytes':old,'new_bytes':new})
        else:
            layers.append(copy.deepcopy(layer));report.append({'rows':w.shape[0],'unique':u.shape[0],'old_bytes':old,'new_bytes':old})
    return nn.Sequential(*layers).eval(),report


def hybrid_attention(q,k,v,*,causal=False,native=None):
    """Torch SDPA by default; explicit native CPU FP64 first-order autograd."""
    import torch
    if type(causal) is not bool: raise TypeError('causal must be bool')
    if native is None: return torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
    from .neural_parity import AttentionCPU
    from torch.autograd.function import once_differentiable
    if type(native) is not AttentionCPU or any(t.device.type!='cpu' or t.dtype!=torch.float64 for t in (q,k,v)): raise ValueError('native attention requires CPU FP64')
    class NativeAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx,a,b,c):
            ctx.save_for_backward(a,b,c)
            return torch.from_numpy(native.forward(*(x.detach().numpy() for x in (a,b,c)),causal=causal))
        @staticmethod
        @once_differentiable
        def backward(ctx,dy):
            return tuple(torch.from_numpy(x) for x in native.backward(*(t.detach().numpy() for t in ctx.saved_tensors),dy.detach().numpy(),causal=causal))
    return NativeAttention.apply(q,k,v)
