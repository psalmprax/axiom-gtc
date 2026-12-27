"""Exact signed Pauli-trie differentiation for the original 8q RY/CNOT block."""
from pathlib import Path
import ctypes as C
import numpy as np


def ent(x,z,layer):
    sign=1
    order=[q for p in range(2) for q in range((layer%2)^p,7,2)]
    for q in reversed(order):
        before=(x&z).bit_count()
        if x>>q&1:x^=1<<(q+1)
        if z>>(q+1)&1:z^=1<<q
        delta=(before-(x&z).bit_count())%4
        if delta not in (0,2):raise ValueError('non-Hermitian Clifford transform')
        sign*=1 if delta==0 else -1
    return x,z,sign


def compile_plan():
    """Trig variables: 2q=sin,2q+1=cos; initial q0..7, second q8..15."""
    obs=[(0,1<<q) for q in range(8)]+[(0,3<<q) for q in range(7)]+[(1<<q,0) for q in range(8)]
    polynomials=[];eliminated=0
    for x,z in obs:
        x,z,s=ent(x,z,1);terms=[(x,z,s,())]
        for q in range(8):
            b=1<<q;n=[]
            for x,z,w,p in terms:
                if bool(x&b)==bool(z&b):n.append((x,z,w,p))
                else:n.extend([(x,z,w,p+(2*(8+q)+1,)),(x^b,z^b,w*(1 if x&b else -1),p+(2*(8+q),))])
            terms=n
        poly={}
        for x,z,w,p in terms:
            x,z,s=ent(x,z,0)
            if x&z:eliminated+=1;continue
            # Initial factors first, second-layer factors afterward. A shared subtree captures repeated prefixes.
            k=tuple(2*q+int(bool(z>>q&1)) for q in range(8) if (x|z)>>q&1)+p
            poly[k]=poly.get(k,0)+w*s
        polynomials.append({k:w for k,w in poly.items() if w})
    paths={():0};nodes=[];out=[]
    for j,poly in enumerate(polynomials):
        for key,w in sorted(poly.items()):
            for k in range(1,len(key)+1):
                p=key[:k]
                if p not in paths:paths[p]=len(paths);nodes.append((paths[p[:-1]],p[-1]))
            out.append((paths[key],j,w))
    return nodes,out,eliminated


class AnalyticTrie:
    def __init__(self):
        self.nodes,self.terms,self.eliminated=compile_plan()
        self.parents,self.variables=np.asarray(self.nodes,dtype=np.uint16).T.copy()
        self.ends,self.outputs=np.asarray([(i,j) for i,j,w in self.terms],dtype=np.uint16).T.copy()
        self.signs=np.asarray([w for i,j,w in self.terms],dtype=np.int16)
        import hashlib,platform
        path=Path(__file__).resolve().parents[2]/'native/analytic_trie/bin/linux-x86_64/libanalytic_trie.so'
        if platform.system()!='Linux' or platform.machine()!='x86_64' or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!='ca4b5ed0cc461b06a43b5d6f18006f37a2dfc99c36055a7555e437d9708b6ada':raise OSError('optional analytic trie native artifact unavailable or mismatched')
        self.lib=C.CDLL(str(path));fn=self.lib.analytic_trie
        fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p];fn.restype=C.c_int;self.fn=fn
    @staticmethod
    def domain(x,theta):
        x=np.ascontiguousarray(x,dtype=float);theta=np.ascontiguousarray(theta,dtype=float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or theta.shape!=(16,) or not np.isfinite(x).all() or not np.isfinite(theta).all():raise ValueError('invalid angles/input')
        return x,theta
    def evaluate(self,x,theta,upstream=None):
        x,theta=self.domain(x,theta);out=np.empty((len(x),23));dx=dt=None
        if upstream is not None:
            upstream=np.ascontiguousarray(upstream,dtype=float)
            if upstream.shape!=(len(x),23) or not np.isfinite(upstream).all():raise ValueError('invalid upstream')
            dx=np.empty_like(x);dt=np.empty_like(theta)
        p=lambda a:None if a is None else a.ctypes.data
        if self.fn(len(x),p(x),p(theta),len(self.nodes),p(self.parents),p(self.variables),len(self.terms),p(self.ends),p(self.outputs),p(self.signs),p(upstream),p(out),p(dx),p(dt)):raise RuntimeError('invalid compiled trie plan')
        return out if upstream is None else (out,dx,dt)
    def features(self,x,theta):return self.evaluate(x,theta)
    def joint_gradient(self,x,theta,upstream):return self.evaluate(x,theta,upstream)[1:]
