"""Preallocated adaptive CPU KV cache. No repeated concatenation of history."""
class AdaptiveKVCache:
    def __init__(self,d,e,*,max_tokens=4096,library=None):
        import torch
        from threading import RLock
        if any(type(x) is not int for x in (d,e,max_tokens)) or min(d,e,max_tokens)<1 or max(d,e)>4096 or max_tokens>16384 or max_tokens*(d+e)>10000000:raise ValueError('cache budget')
        self.d=d;self.e=e;self.limit=max_tokens;self.size=0;self.used=0;self._ids={};self._lock=RLock()
        self.keys=torch.empty((max_tokens,d),dtype=torch.float64);self.sums=torch.empty((max_tokens,e),dtype=torch.float64);self.counts=torch.empty(max_tokens,dtype=torch.float64)
        self._native=None;self._scores=None
        if library is not None:
            import ctypes as C
            self._lib=C.CDLL(str(library));self._native=self._lib.gtc_kv_group_step64
            self._native.argtypes=[C.c_void_p]*8+[C.c_size_t]*5;self._native.restype=C.c_int
            self._scores=torch.empty(max_tokens,dtype=torch.float64)
    def step(self,q,k,v):
        import torch,math
        if any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.dtype!=torch.float64 or t.requires_grad or t.ndim!=1 or not torch.isfinite(t).all().item() for t in (q,k,v)) or q.numel()!=self.d or k.numel()!=self.d or v.numel()!=self.e:raise ValueError('cache input')
        with self._lock:
            if self.size>=self.limit:raise ValueError('cache full')
            key=k.contiguous().numpy().tobytes();j=self._ids.get(key,self.used);new=j==self.used
            if self._native is not None and self.used+int(new)<self.size+1:
                q,k,v=(t.contiguous() for t in (q,k,v));y=torch.empty(self.e,dtype=torch.float64)
                args=[t.data_ptr() for t in (q,k,v,self.keys,self.sums,self.counts,self._scores,y)]
                if self._native(*args,self.d,self.e,self.limit,self.used,j):raise ValueError('native cache step rejected')
                if new:self._ids[key]=j
                self.used+=int(new);self.size+=1;self.route='native_grouped'
                return y
            old=None if new else self.sums[j].clone()
            if new:self.keys[j].copy_(k);self.sums[j].copy_(v);self.counts[j]=1
            else:self.sums[j].add_(v);self.counts[j]+=1
            u=self.used+int(new);size=self.size+1
            try:
                if not torch.isfinite(self.sums[j]).all().item():raise ValueError('cache overflow')
                if u==size:
                    y=torch.nn.functional.scaled_dot_product_attention(q.view(1,1,1,-1),self.keys[:u].view(1,1,u,-1),self.sums[:u].view(1,1,u,-1))[0,0,0]
                    route='sdpa_unique'
                else:
                    c=self.counts[:u];z=self.keys[:u]@q/math.sqrt(self.d)+c.log()
                    y=z.softmax(0)@(self.sums[:u]/c[:,None]);route='grouped'
                if not torch.isfinite(y).all().item():raise ValueError('cache output overflow')
            except BaseException:
                if not new:self.sums[j].copy_(old);self.counts[j]-=1
                raise
            if new:self._ids[key]=j
            self.used=u;self.size=size;self.route=route
            return y
    @property
    def allocated_tensor_bytes(self):return self.limit*8*(self.d+self.e+1+int(self._scores is not None))
    @property
    def logical_bytes(self):return self.used*8*(self.d+self.e+1)
