"""Quantum-native phase readout with exact binary contraction and analytic VJP.

Continuous phase angles enter exp(i*a_j*Z^mask/2). No 2**n state allocation.
The same compiled real trigonometric polynomial handles forward and gradients.
This is a variational feature block, not a physical quantum advantage claim.
"""
from pathlib import Path
import math
import numpy as np
from .geometric_phase_chart import _reduce, _xor_selected

# Two cyclic interference motifs. Four crossing edges make a nonempty
# kernel on opposite-site X shifts. Readouts also span both motifs.
EDGES=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4))
MASKS=tuple(1<<j for j in range(8))+tuple((1<<i)|(1<<j) for i,j in EDGES)
OBS=tuple((1<<i,0) for i in range(8))+tuple((1<<i,1<<i) for i in range(8))+tuple(
    ((1<<i)|(1<<j),0) for i,j in ((0,2),(1,3),(4,6),(5,7),(0,4),(2,6),(1,5)))


def compile_features(n,masks,observables,*,max_terms=20000,interference=True,angle_ids=None):
    """Compile the exact Fourier-character coefficients, independent of angles."""
    if type(n) is not int or not 1<=n<=4096 or not 1<=len(masks)<=256:
        raise ValueError("width or phase-generator count")
    if type(max_terms) is not int or not 1<=max_terms<=1_000_000:
        raise ValueError("term cap")
    if not 1<=len(observables)<=256 or any(type(m) is not int or not 0<m<(1<<n) for m in masks):
        raise ValueError("mask/observable count")
    for x,z in observables:
        if any(type(m) is not int or not 0<=m<(1<<n) for m in (x,z)):
            raise ValueError("observable mask")
    angle_ids=tuple(range(len(masks))) if angle_ids is None else tuple(angle_ids)
    if len(angle_ids)!=len(masks) or any(type(i) is not int or not 0<=i<64 for i in angle_ids):
        raise ValueError("angle sharing map")
    polys=[]; nullities=[]; total=0
    for x,z in observables:
        active=[j for j,m in enumerate(masks) if (m&x).bit_count()%2]
        pivots={};kernel=[]
        for j in active:
            remainder,tag=_reduce(masks[j],pivots)
            if remainder:pivots[remainder.bit_length()-1]=remainder,tag^(1<<j)
            else:kernel.append(tag^(1<<j))
        residual,choice=_reduce(z,pivots)
        poly={};nullities.append(len(kernel))
        if residual==0:
            needed=(1<<len(kernel)) if interference else 1
            if total+needed>max_terms:raise ValueError("phase feature polynomial exceeds term cap")
            total+=needed
            for assignment in range(needed):
                subset=choice^_xor_selected(kernel,assignment)
                phase=((x&z).bit_count()+subset.bit_count())%4
                if phase%2:raise ArithmeticError("non-Hermitian coefficient")
                # Variable 2j = sin(a_j); 2j+1 = cos(a_j).
                key=tuple(sorted(2*angle_ids[j]+int(not (subset>>j&1)) for j in active))
                poly[key]=poly.get(key,0)+(1 if phase==0 else -1)
        polys.append({k:c for k,c in poly.items() if c})
    # Share exact polynomial prefixes, never divide by trig factors.
    paths={():0};nodes=[];terms=[]
    for j,poly in enumerate(polys):
        for path,c in sorted(poly.items()):
            for k in range(1,len(path)+1):
                prev=path[:k]
                if prev not in paths:
                    paths[prev]=len(paths);nodes.append((paths[prev[:-1]],prev[-1]))
            terms.append((paths[path],j,c))
    return nodes,terms,tuple(nullities)


class PhasePolynomial:
    """Reusable generic forward and reverse-mode polynomial plan."""
    def __init__(self,n=8,masks=MASKS,observables=OBS,library=None,interference=True,angle_ids=None):
        self.n=n;self.masks=tuple(masks);self.observables=tuple(observables)
        self.angle_ids=tuple(range(len(self.masks))) if angle_ids is None else tuple(angle_ids)
        self.nodes,self.terms,self.nullities=compile_features(n,self.masks,self.observables,interference=interference,angle_ids=self.angle_ids)
        self.angle_count=1+max(self.angle_ids)
        self.lib=None
        if library is not None:
            import ctypes as C
            if len(self.nodes)>1024 or len(self.terms)>4096:raise ValueError("native plan capacity")
            self.parents=np.ascontiguousarray([p for p,v in self.nodes],dtype=np.uint16)
            self.variables=np.ascontiguousarray([v for p,v in self.nodes],dtype=np.uint16)
            self.ends=np.ascontiguousarray([e for e,o,c in self.terms],dtype=np.uint16)
            self.outputs=np.ascontiguousarray([o for e,o,c in self.terms],dtype=np.uint16)
            self.signs=np.ascontiguousarray([c for e,o,c in self.terms],dtype=np.int16)
            self.lib=C.CDLL(str(Path(library).resolve()));self.fn=self.lib.phase_polynomial
            self.fn.argtypes=[C.c_size_t,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]
            self.fn.restype=C.c_int

    def evaluate(self,a,upstream=None):
        a=np.ascontiguousarray(a,dtype=float)
        if a.ndim!=2 or a.shape[1]!=self.angle_count or not 1<=len(a)<=1024 or not np.isfinite(a).all():
            raise ValueError("phase angle batch")
        nout=len(self.observables)
        if upstream is not None:
            upstream=np.ascontiguousarray(upstream,dtype=float)
            if upstream.shape!=(len(a),nout) or not np.isfinite(upstream).all():
                raise ValueError("upstream batch")
        if self.lib is not None:
            out=np.empty((len(a),nout));da=None if upstream is None else np.empty_like(a)
            ptr=lambda v:None if v is None else v.ctypes.data
            if self.fn(len(a),self.angle_count,nout,ptr(a),len(self.nodes),ptr(self.parents),
                       ptr(self.variables),len(self.terms),ptr(self.ends),ptr(self.outputs),
                       ptr(self.signs),ptr(upstream),ptr(out),ptr(da)):
                raise RuntimeError("native phase polynomial rejected plan")
            return out if upstream is None else (out,da)
        sin,cos=np.sin(a),np.cos(a)
        factors=np.stack((sin,cos),axis=2).reshape(len(a),-1).T
        values=np.empty((len(self.nodes)+1,len(a)));values[0]=1
        for i,(p,v) in enumerate(self.nodes,1):values[i]=values[p]*factors[v]
        out=np.zeros((len(a),nout))
        for end,j,c in self.terms:out[:,j]+=c*values[end]
        if upstream is None:return out
        adj=np.zeros_like(values);df=np.zeros_like(factors)
        for end,j,c in self.terms:adj[end]+=c*upstream[:,j]
        for i in reversed(range(1,len(self.nodes)+1)):
            p,v=self.nodes[i-1]
            df[v]+=adj[i]*values[p];adj[p]+=adj[i]*factors[v]
        da=df[::2].T*cos-df[1::2].T*sin
        return out,da


class ContinuumPhaseFeatures:
    """16 trained offsets and 8 hidden data inputs, 23 Pauli observables.

    Edges may carry data-dependent angles. The optional fixed-edge variant
    uses exactly the same circuit and parameter count.
    """
    def __init__(self,*,library=None,data_edges=True,interference=True,observables=OBS):
        self.plan=PhasePolynomial(library=library,interference=interference,observables=observables);self.data_edges=data_edges
        self.left=np.array([i for i,j in EDGES]);self.right=np.array([j for i,j in EDGES])

    def angles(self,x,theta):
        x=np.asarray(x,float);theta=np.asarray(theta,float)
        if x.ndim!=2 or x.shape[1]!=8 or not 1<=len(x)<=1024 or theta.shape!=(16,) or not np.isfinite(x).all() or not np.isfinite(theta).all():
            raise ValueError("feature input/parameters")
        a=np.empty((len(x),16));a[:,:8]=np.pi/2*x+theta[:8]
        a[:,8:]=theta[8:]
        if self.data_edges:a[:,8:]+=np.pi/2*x[:,self.left]*x[:,self.right]
        return a

    def features(self,x,theta):return self.plan.evaluate(self.angles(x,theta))

    def joint_gradient(self,x,theta,upstream):
        _,da=self.plan.evaluate(self.angles(x,theta),upstream)
        dx=np.pi/2*da[:,:8]
        if self.data_edges:
            for j,(u,v) in enumerate(EDGES):
                d=np.pi/2*da[:,8+j];dx[:,u]+=d*x[:,v];dx[:,v]+=d*x[:,u]
        return dx,da.sum(0)


class ClassicalTrigFeatures(ContinuumPhaseFeatures):
    """Parameter-matched sinusoidal control sharing the same input angles.

    No quantum character product or interference: first eight sines,
    first eight cosines and seven fixed edge-sine differences.
    """
    def features(self,x,theta):
        a=self.angles(x,theta)
        return np.concatenate((np.sin(a[:,:8]),np.cos(a[:,:8]),np.diff(np.sin(a[:,8:]),axis=1)/math.sqrt(2)),1)

    def joint_gradient(self,x,theta,upstream):
        a=self.angles(x,theta);da=np.zeros_like(a)
        da[:,:8]=upstream[:,:8]*np.cos(a[:,:8])-upstream[:,8:16]*np.sin(a[:,:8])
        edge=np.zeros((len(a),8))
        edge[:,:7]-=upstream[:,16:]/math.sqrt(2);edge[:,1:]+=upstream[:,16:]/math.sqrt(2)
        da[:,8:]=edge*np.cos(a[:,8:])
        dx=np.pi/2*da[:,:8]
        if self.data_edges:
            for j,(u,v) in enumerate(EDGES):
                d=np.pi/2*da[:,8+j];dx[:,u]+=d*x[:,v];dx[:,v]+=d*x[:,u]
        return dx,da.sum(0)


# 64 physical wires, 16 connected plaquettes with cyclic phase edges, and
# bridges between all neighboring plaquettes. Each of 144 phase generators
# shares one of 16 scalar angle variables; this does not add model weights.
WIDE_MASKS=tuple(1<<j for j in range(64))+tuple(
    (1<<(4*b+j))|(1<<(4*b+(j+1)%4)) for b in range(16) for j in range(4))+tuple(
    (1<<(4*b+3))|(1<<(4*((b+1)%16))) for b in range(16))
WIDE_ANGLES=tuple(j%8 for j in range(64))+tuple(8+(4*b+j)%8 for b in range(16) for j in range(4))+tuple(
    8+b%8 for b in range(16))
WIDE_OBS=tuple((1<<(9*j),0) for j in range(8))+tuple((1<<(9*j),1<<(9*j)) for j in range(8))+tuple(
    (((1<<(4*b))|(1<<(4*b+2))|(1<<(4*(b+8)))|(1<<(4*(b+8)+2))),0) for b in range(6))+(((1<<64)-1,0),)


class WideContinuumPhaseFeatures(ContinuumPhaseFeatures):
    """Fixed 64-wire connected phase chart, same 16 learned offsets.

    Parameter tying is explicit and all amplitudes remain implicit. The
    supported 23 observables include remote plaquette interference and a
    global X product, not arbitrary 64-wire circuit simulation.
    """
    def __init__(self,*,library=None):
        self.plan=PhasePolynomial(64,WIDE_MASKS,WIDE_OBS,library=library,angle_ids=WIDE_ANGLES)
        self.data_edges=True
        self.left=np.array([i for i,j in EDGES]);self.right=np.array([j for i,j in EDGES])
