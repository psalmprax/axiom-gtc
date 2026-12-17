import ctypes as C
class ConvTrainingCPU:
    """Native FP64 convolution and first-order gradients, no bias."""
    def __init__(self,library):
        self.lib=C.CDLL(str(library));self.fn=self.lib.gtc_conv64;self.fn.argtypes=[C.c_void_p]*11+[C.c_size_t]*7+[C.c_int];self.fn.restype=C.c_int
    def run(self,x,w,*,dy=None,stride=1,padding=0,dilation=1,groups=1):
        import numpy as np,math
        if any(type(t) is not np.ndarray or t.dtype!=np.float64 or not t.size or t.size>10000000 for t in (x,w)) or x.ndim not in (3,4,5) or w.ndim!=x.ndim:raise ValueError('invalid FP64 convolution arrays')
        n,ci,*shape=x.shape;co,cg,*kernel=w.shape;d=len(shape)
        if type(groups) is not int or not 1<=groups<=4096 or ci!=cg*groups or co%groups:raise ValueError('invalid groups')
        def axis(v,low):
            v=(v,)*d if type(v) is int else tuple(v)
            if len(v)!=d or any(type(i) is not int or not low<=i<=4096 for i in v):raise ValueError('invalid axis')
            return v
        st,pa,di=axis(stride,1),axis(padding,0),axis(dilation,1);out=tuple((s+2*p-(k-1)*z-1)//t+1 for s,p,k,z,t in zip(shape,pa,kernel,di,st));ys=(n,co,*out)
        if min(out)<=0 or n*co*math.prod(out)>10000000 or n*math.prod(out)*w.size>100000000:raise ValueError('convolution work budget')
        if dy is not None and (type(dy) is not np.ndarray or dy.dtype!=np.float64 or dy.shape!=ys):raise ValueError('invalid gradient')
        x=np.ascontiguousarray(x);w=np.ascontiguousarray(w);A=C.c_size_t*3;sh,ke,st,di=[A(*((1,)*(3-d)+tuple(t))) for t in (shape,kernel,st,di)];pa=A(*((0,)*(3-d)+pa))
        if dy is None:y=np.empty(ys,np.float64);ptr=(None,y.ctypes.data,None,None)
        else:dy=np.ascontiguousarray(dy);dx=np.empty_like(x);dw=np.empty_like(w);ptr=(dy.ctypes.data,None,dx.ctypes.data,dw.ctypes.data)
        if self.fn(x.ctypes.data,w.ctypes.data,*ptr,sh,ke,st,pa,di,n,ci,co,groups,x.size,w.size,math.prod(ys),int(dy is not None)):raise ValueError('native convolution training rejected')
        return y if dy is None else (dx,dw)
