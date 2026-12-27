"""Frozen RY/CNOT checkpoint readout; exact symbolic Pauli support, numeric sin/cos."""
import math
import numpy as np

def ent(x,z,layer):
    sign=1
    order=[q for p in range(2) for q in range((layer%2)^p,7,2)]
    for q in reversed(order):
        before=(x&z).bit_count()
        if x>>q&1:x^=1<<(q+1)
        if z>>(q+1)&1:z^=1<<q
        sign*=1 if (before-(x&z).bit_count())%4==0 else -1
    return x,z,sign

def compile_readout(theta):
    if np.asarray(theta).shape!=(16,) or not np.isfinite(theta).all():raise ValueError('invalid angles')
    obs=[(0,1<<q) for q in range(8)]+[(0,3<<q) for q in range(7)]+[(1<<q,0) for q in range(8)]
    polynomials=[];eliminated=0
    for x,z in obs:
        x,z,s=ent(x,z,1);terms=[(x,z,float(s))]
        for q in range(8):
            b=1<<q;c,s=math.cos(float(theta[8+q])),math.sin(float(theta[8+q]));n=[]
            for x,z,w in terms:
                if bool(x&b)==bool(z&b):n.append((x,z,w))
                else:n.extend([(x,z,w*c),(x^b,z^b,w*(s if x&b else -s))])
            terms=n
        poly={}
        for x,z,w in terms:
            x,z,s=ent(x,z,0)
            if x&z:eliminated+=1;continue
            poly[x,z]=poly.get((x,z),0)+w*s
        polynomials.append(poly)
    keys=sorted(set().union(*polynomials));coef=np.array([[p.get(k,0) for p in polynomials] for k in keys]);return keys,coef,eliminated

class FrozenReadout:
    def __init__(self,theta,projection=None):
        self.theta=np.asarray(theta,dtype=np.float64).copy();self.keys,self.coef,self.eliminated=compile_readout(self.theta)
        # Optimized common monomial trie: parents prefix shared by different readouts.
        paths={():0};nodes=[];ends=[]
        for x,z in self.keys:
            path=tuple(2*q+int(bool(z>>q&1)) for q in range(8) if (x|z)>>q&1)
            for j in range(1,len(path)+1):
                p=path[:j]
                if p not in paths:paths[p]=len(paths);nodes.append((paths[p[:-1]],p[-1]))
            ends.append(paths[path])
        self.nodes=nodes;self.ends=np.array(ends);self.projection=None if projection is None else np.asarray(projection,dtype=float)
        if self.projection is not None:
            if self.projection.ndim!=2 or self.projection.shape[1]!=23 or not np.isfinite(self.projection).all():raise ValueError('projection shape')
            self.coef=self.coef@self.projection.T
    def __call__(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or not np.isfinite(x).all():raise ValueError('invalid input')
        a=np.pi*x/2+self.theta[:8];f=np.stack((np.sin(a),np.cos(a)),axis=2).reshape(len(x),16).T
        v=np.empty((1+len(self.nodes),len(x)));v[0]=1
        for i,(p,j) in enumerate(self.nodes,1):v[i]=v[p]*f[j]
        return v[self.ends].T@self.coef

class NativeFrozenReadout(FrozenReadout):
    """Optional bounded C monomial executor, same exact symbolic coefficient table."""
    def __init__(self,theta,projection=None):
        super().__init__(theta,projection)
        import ctypes as C
        from pathlib import Path
        import hashlib,platform
        path=Path(__file__).resolve().parents[2]/'native/monomial_trie/bin/linux-x86_64/libmonomial_trie.so'
        if platform.system()!='Linux' or platform.machine()!='x86_64' or not path.is_file():raise OSError('optional native monomial backend unavailable')
        if hashlib.sha256(path.read_bytes()).hexdigest()!='6525c26424a74f966f58fbb0908fc3c092c75ff3dfdd5ad8af03060a1ab9e8a2':raise OSError('native monomial backend hash mismatch')
        self.lib=C.CDLL(str(path));self.fn=self.lib.monomial_trie
        self.fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p];self.fn.restype=C.c_int
        self.p,self.var=np.array(self.nodes,dtype=np.uint16).T.copy();self.e=np.array(self.ends,dtype=np.uint16);self.theta=np.ascontiguousarray(self.theta)
    def __call__(self,x):
        x=np.ascontiguousarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or not np.isfinite(x).all():raise ValueError('invalid input')
        v=np.empty((len(x),len(self.ends)));p=lambda a:a.ctypes.data
        if self.fn(len(x),p(x),p(self.theta),len(self.nodes),p(self.p),p(self.var),len(self.ends),p(self.e),p(v)):raise RuntimeError('invalid compiled monomial plan')
        return v@self.coef

def select_readout(theta,projection,*,batch=384,min_speedup=1.1):
    """Select only an equivalent faster route on fixed synthetic hidden inputs, not holdout labels."""
    from axiom_gtc.native_qfeat8 import NativeQuantumFeatures
    import statistics,time
    ref=NativeQuantumFeatures();theta=np.asarray(theta,float).copy();projection=np.asarray(projection,float).copy()
    native=lambda x:ref.features(x,theta)@projection.T
    routes={'incumbent':native,'compiled':FrozenReadout(theta,projection)}
    try:routes['compiled-native']=NativeFrozenReadout(theta,projection)
    except (OSError,FileNotFoundError):pass
    rng=np.random.default_rng(3492);x=rng.uniform(-1,1,(batch,8));truth=native(x)
    times={};errors={}
    for k,f in routes.items():errors[k]=float(np.max(abs(f(x)-truth)));times[k]=[]
    for i in range(7):
        for k in (list(routes) if i%2==0 else list(reversed(routes))):
            if errors[k]>1e-10:continue
            start=time.perf_counter();routes[k](x);times[k].append(time.perf_counter()-start)
    med={k:statistics.median(v) for k,v in times.items() if v};admitted=[k for k in med if errors[k]<=1e-10 and med['incumbent']>=min_speedup*med[k]]
    chosen=min(admitted,key=med.get) if admitted else 'incumbent'
    return routes[chosen],{'selected':chosen,'median_seconds':med,'errors':errors,'minimum_speedup':min_speedup,'calibration_batch':batch}
