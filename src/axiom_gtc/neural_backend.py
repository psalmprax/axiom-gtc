"""Optional bounded CPU integer neural primitives and torch experiments."""
import ctypes as C

class NeuralCPU:
    def __init__(self,library):
        self.lib=C.CDLL(str(library));S=C.c_size_t;V=C.c_void_p
        self.conv=self.lib.gtc_neural_conv_i8;self.conv.argtypes=[V]*8+[S]*7+[C.c_int];self.conv.restype=C.c_int
        self.linear=self.lib.gtc_neural_linear_i4;self.linear.argtypes=[V]*3+[S]*6+[C.c_int];self.linear.restype=C.c_int
        self._linear8=getattr(self.lib,'gtc_neural_linear_i8',None)
        if self._linear8 is not None:self._linear8.argtypes=self.linear.argtypes;self._linear8.restype=C.c_int
    def cross_correlation(self,x,w,*,stride=1,padding=0,dilation=1,groups=1,zero_point=0):
        import numpy as np
        if type(x) is not np.ndarray or type(w) is not np.ndarray or x.dtype!=np.int8 or w.dtype!=np.int8 or x.ndim not in (3,4,5) or w.ndim!=x.ndim:raise TypeError('require NCHW-style int8 arrays')
        n,ci,*shape=x.shape;co,cg,*kernel=w.shape;d=len(shape)
        if type(groups) is not int or not 1<=groups<=4096 or ci!=cg*groups or co%groups or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid groups/zero point')
        def axis(v,low):
            v=(v,)*d if type(v) is int else tuple(v)
            if len(v)!=d or any(type(i) is not int or not low<=i<=4096 for i in v):raise ValueError('invalid axis setting')
            return v
        st,pa,di=axis(stride,1),axis(padding,0),axis(dilation,1)
        os=tuple((s+2*p-(k-1)*z-1)//t+1 for s,p,k,z,t in zip(shape,pa,kernel,di,st))
        import math
        if min(n,ci,co,cg,*shape,*kernel,*os)<=0 or max(n,ci,co,*shape,*kernel)>4096 or max(x.size,w.size,n*co*math.prod(os))>10000000:raise ValueError('shape budget')
        x=np.ascontiguousarray(x);w=np.ascontiguousarray(w);y=np.empty((n,co,*os),dtype=np.int64)
        A=C.c_size_t*3
        arrays=[A(*((1,)*(3-d)+tuple(v))) for v in (shape,kernel,st,di)]
        pads=A(*((0,)*(3-d)+pa))
        status=self.conv(x.ctypes.data,w.ctypes.data,y.ctypes.data,arrays[0],arrays[1],arrays[2],pads,arrays[3],n,ci,co,groups,x.size,w.size,y.size,zero_point)
        if status:raise ValueError('native convolution rejected')
        return y
    def linear_int4(self,x,packed,in_features,*,zero_point=0):
        import numpy as np
        if type(x) is not np.ndarray or type(packed) is not np.ndarray or x.dtype!=np.int8 or packed.dtype!=np.uint8 or x.ndim!=2 or packed.ndim!=2:raise TypeError('invalid linear arrays')
        if type(in_features) is not int or not 1<=in_features<=1000000 or x.shape[1]!=in_features or packed.shape[1]!=(in_features+1)//2 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid linear dimensions')
        r=x.shape[0];o=packed.shape[0]
        if not r or not o or max(x.size,packed.size,r*o)>10000000:raise ValueError('linear size budget')
        x=np.ascontiguousarray(x);packed=np.ascontiguousarray(packed);y=np.empty((r,o),dtype=np.int64)
        if self.linear(x.ctypes.data,packed.ctypes.data,y.ctypes.data,r,in_features,o,x.size,packed.size,y.size,zero_point):raise ValueError('native linear rejected')
        return y
    def linear_int8(self,x,w,*,zero_point=0):
        """Exact INT8 linear; SIMD when available, legacy convolution fallback."""
        import numpy as np
        if type(x) is not np.ndarray or type(w) is not np.ndarray or x.ndim!=2 or w.ndim!=2 or x.dtype!=np.int8 or w.dtype!=np.int8:raise TypeError('require int8 matrices')
        if self._linear8 is None:return self.cross_correlation(x[:,:,None],w[:,:,None],zero_point=zero_point)[:,:,0]
        rows,n=x.shape;o=w.shape[0]
        if not rows or not n or not o or w.shape[1]!=n or max(x.size,w.size,rows*o)>10000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid linear dimensions')
        x=np.ascontiguousarray(x);w=np.ascontiguousarray(w);y=np.empty((rows,o),np.int64)
        if self._linear8(x.ctypes.data,w.ctypes.data,y.ctypes.data,rows,n,o,x.size,w.size,y.size,zero_point):raise ValueError('native INT8 linear rejected')
        return y

def pack_int4(w):
    import numpy as np
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2:raise TypeError('require int8 matrix')
    if not w.size or w.size>10000000 or w.min()< -8 or w.max()>7:raise ValueError('int4 range/size')
    v=w.astype(np.uint8)&15;out=v[:,::2].copy();out[:,:w.shape[1]//2]|=v[:,1::2]<<4
    return out

def blocked_attention(q,k,v,*,block=64,causal=False):
    """Torch differentiable query tiling; CPU/CUDA via torch, not native CUDA."""
    import torch,math
    if type(block) is not int or not 1<=block<=4096 or type(causal) is not bool:raise ValueError('invalid attention settings')
    if q.ndim!=4 or k.ndim!=4 or v.ndim!=4 or q.shape[:2]!=k.shape[:2] or k.shape[:3]!=v.shape[:3] or q.shape[-1]!=k.shape[-1] or q.shape[-2]==0 or k.shape[-2]==0 or q.shape[-1]==0 or (causal and q.shape[-2]!=k.shape[-2]):raise ValueError('invalid attention shape')
    out=[]
    for i in range(0,q.shape[-2],block):
        z=q[:,:,i:i+block]@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
        if causal:
            mask=torch.arange(k.shape[-2],device=q.device)[None,:]>torch.arange(i,min(i+block,q.shape[-2]),device=q.device)[:,None]
            z=z.masked_fill(mask,float('-inf'))
        out.append(z.softmax(-1)@v)
    return torch.cat(out,dim=-2)
