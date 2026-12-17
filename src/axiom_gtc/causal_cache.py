"""Inference-only exact-key prefix aggregation, CPU floating tensors."""
class CausalKeyCache:
    def __init__(self,features,value_features,*,max_tokens=4096):
        if any(type(x) is not int for x in (features,value_features,max_tokens)) or not 1<=features<=4096 or not 1<=value_features<=4096 or not 1<=max_tokens<=16384 or max_tokens*(features+value_features)>10000000:raise ValueError('cache budget')
        self.d=features;self.e=value_features;self.limit=max_tokens;self.size=0;self.used=0;self._ids={};self._keys=None
    def step(self,q,k,v):
        import torch,math
        if any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.dtype!=torch.float64 or t.requires_grad or t.ndim!=1 or not torch.isfinite(t).all().item() for t in (q,k,v)) or q.numel()!=self.d or k.numel()!=self.d or v.numel()!=self.e or self.size>=self.limit:raise ValueError('invalid cache step')
        key=k.contiguous().numpy().tobytes();j=self._ids.get(key)
        if j is None:j=self.used
        if self._keys is None or j==len(self._keys):
            capacity=min(self.limit, max(1,2*self.used))
            keys=torch.empty((capacity,self.d),dtype=torch.float64);sums=torch.zeros((capacity,self.e),dtype=torch.float64);counts=torch.zeros(capacity,dtype=torch.float64)
            if self.used:keys[:self.used]=self._keys[:self.used];sums[:self.used]=self._sums[:self.used];counts[:self.used]=self._counts[:self.used]
            self._keys,self._sums,self._counts=keys,sums,counts
        total=self._sums[j]+v
        if not torch.isfinite(total).all().item():raise ValueError('cache sum overflow')
        if j==self.used:self._ids[key]=j;self._keys[j].copy_(k);self.used+=1
        self._sums[j].copy_(total);self._counts[j]+=1;self.size+=1
        count=self._counts[:self.used];scores=self._keys[:self.used]@q/math.sqrt(self.d)+count.log()
        return scores.softmax(0)@(self._sums[:self.used]/count[:,None])
    @property
    def allocated_tensor_bytes(self):return 0 if self._keys is None else len(self._keys)*8*(self.d+self.e+1)
    @property
    def logical_bytes(self):return self.used*(8*(self.d+self.e+1))

def native_causal_groups(library,q,k,v):
    """One native call for a full causal sequence, prefix groups built incrementally."""
    import torch,ctypes as C
    if any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.dtype!=torch.float64 or t.requires_grad or t.ndim!=2 or not t.numel() for t in (q,k,v)) or q.shape!=k.shape or q.shape[0]!=v.shape[0]:raise ValueError('invalid native causal tensors')
    n,d=q.shape;e=v.shape[1]
    if n>16384 or max(d,e)>4096 or n*n*max(d,e)>200000000 or n*max(d,e)>10000000:raise ValueError('causal work budget')
    q,k,v=(t.contiguous() for t in (q,k,v));y=torch.empty_like(v);u=C.c_size_t();f=C.CDLL(str(library)).gtc_causal_group64;f.argtypes=[C.c_void_p]*4+[C.c_size_t]*3+[C.POINTER(C.c_size_t)];f.restype=C.c_int
    if f(q.data_ptr(),k.data_ptr(),v.data_ptr(),y.data_ptr(),n,d,e,C.byref(u)):raise ValueError('native causal group rejected')
    return y,u.value
