"""Noncommuting amplitude/phase feature block with exact polynomial VJP.

Prepare a complex Bloch product state Rz(b_i) Ry(b_i)|0>, then entangle
with edge ZZ rotations. Heisenberg expansion over anticommuting generators
gives exact integer sine/cosine polynomials; no statevector is needed.
A parameter-matched product-state control uses the same sixteen angles
but local Rz(a_i) instead of the entangling edges.
"""
from collections import defaultdict
from dataclasses import dataclass
import itertools,math
import numpy as np
from .continuum_phase_features import EDGES
from .continuum_phase_dag import PhaseProductDAG

N=8
MASK=(1<<N)-1
def pauli_poly(obs,edges=EDGES,*,mode='entangled',max_terms=20000):
    x,z=obs
    if type(x) is not int or type(z) is not int or not 0<=x<=MASK or not 0<=z<=MASK:raise ValueError('Pauli mask')
    if mode not in ('entangled','product','interference_ablation'):raise ValueError('mode')
    if len(edges)!=8 or any(type(i) is not int or type(j) is not int or not 0<=i<8 or not 0<=j<8 or i==j for i,j in edges):raise ValueError('eight edges required')
    # Pauli convention i^phase X^x Z^z. Conjugation by exp(-ia A/2)
    # gives cos(a) P + sin(a) i A P for anticommuting A.
    phase=(x&z).bit_count()%4;rows=[(z,phase,())]
    if mode!='product':
        for k,(i,j) in enumerate(edges):
            m=(1<<i)|(1<<j)
            if not ((m&x).bit_count()&1):continue
            base=2*(8+k)
            old=rows;rows=[(zz,s,f+(base+1,)) for zz,s,f in old]
            if mode!='interference_ablation':
                rows.extend((zz^m,(s+1+2*((m&x).bit_count()&1))%4,f+(base,)) for zz,s,f in old)
            if len(rows)>max_terms:raise ValueError('feature expansion cap')
    poly=defaultdict(int)
    for zz,s,f in rows:
        sg=(s-(x&zz).bit_count())%4
        if sg not in (0,2):raise ArithmeticError('non-Hermitian term')
        factors=list(f)
        for i in range(8):
            a,b=(x>>i)&1,(zz>>i)&1
            if not a:
                if b:factors.append(2*i+1)
            else:
                # After Ry(b_i), local X=sin(b_i), Z=cos(b_i).
                # Rz(b_i) for entangled arm; Rz(a_i) for product control.
                factors.append(2*i)
                phi=i if mode!='product' else 8+i
                factors.append(2*phi+int(not b))
        poly[tuple(sorted(factors))]+=1 if sg==0 else -1
    return {f:c for f,c in poly.items() if c}

@dataclass
class PolynomialPlan:
    observables:tuple
    nodes:tuple
    terms:tuple
    angle_count:int=16
    n:int=8

def plan_from_polys(polys,obs):
    if len(polys)!=len(obs) or not polys or len(polys)>4096:raise ValueError('dictionary size')
    paths={():0};nodes=[];terms=[]
    for j,p in enumerate(polys):
        for path,c in sorted(p.items()):
            for k in range(1,len(path)+1):
                prefix=path[:k]
                if prefix not in paths:
                    paths[prefix]=len(paths);nodes.append((paths[prefix[:-1]],prefix[-1]))
            terms.append((paths[path],j,c))
    return PolynomialPlan(tuple(obs),tuple(nodes),tuple(terms))

def compile_coherent(observables,edges=EDGES,*,mode='entangled',library=None):
    p=plan_from_polys([pauli_poly(o,edges,mode=mode) for o in observables],observables)
    # Existing verified shared-product evaluator supports generic integer
    # polynomials; no dependence on the original phase-only geometry.
    return PhaseProductDAG(p,library)

def all_low_weight_observables():
    # Complete weight<=2 Pauli dictionary, plus balanced weight-three Z/X/Y
    # motifs on the two four-cycles. A zero-observable constant is excluded.
    out=[]
    for k in (1,2):
        for wires in itertools.combinations(range(8),k):
            for axes in itertools.product((1,2,3),repeat=k):
                x=sum(1<<w for w,a in zip(wires,axes) if a&1);z=sum(1<<w for w,a in zip(wires,axes) if a&2)
                out.append((x,z))
    for block in (0,4):
        for wires in itertools.combinations(range(block,block+4),3):
            for axes in ((1,1,1),(3,3,3),(1,3,2),(2,1,3),(1,2,1),(3,2,3),(2,2,2)):
                x=sum(1<<w for w,a in zip(wires,axes) if a&1);z=sum(1<<w for w,a in zip(wires,axes) if a&2);out.append((x,z))
    return tuple(dict.fromkeys(out))

def classical_dictionary():
    # An equally expressive input-angle ablation: exact first/second-order
    # trig monomials over all sixteen shared angles. Same feature count at
    # admission; dictionary pair count deliberately exceeds quantum pool.
    keys=[(i,) for i in range(32)]
    keys.extend((i,j) for i in range(32) for j in range(i,32))
    return tuple(keys)

def compile_classical(keys,library=None):
    p=plan_from_polys([{tuple(v):1} for v in keys],keys)
    return PhaseProductDAG(p,library)

class CoherentAmplitudeFeatures:
    def __init__(self,observables,*,edges=EDGES,mode='entangled',library=None):
        self.edges=tuple(edges);self.mode=mode;self.observables=tuple(observables)
        self.left=np.array([i for i,j in edges]);self.right=np.array([j for i,j in edges])
        self.plan=compile_classical(observables,library) if mode=='classical' else compile_coherent(observables,edges,mode=mode,library=library)
    def angles(self,x,theta):
        x=np.asarray(x,float);theta=np.asarray(theta,float)
        if x.ndim!=2 or x.shape[1]!=8 or theta.shape!=(16,) or not np.isfinite(x).all() or not np.isfinite(theta).all():raise ValueError('angle domain')
        a=np.empty((len(x),16));a[:,:8]=np.pi/2*x+theta[:8];a[:,8:]=np.pi/2*x[:,self.left]*x[:,self.right]+theta[8:]
        return a
    def features(self,x,theta):
        a=self.angles(x,theta);return np.concatenate([self.plan.evaluate(a[i:i+1024]) for i in range(0,len(a),1024)])
    def joint_gradient(self,x,theta,upstream):
        a=self.angles(x,theta);da=np.concatenate([self.plan.evaluate(a[i:i+1024],upstream[i:i+1024])[1] for i in range(0,len(a),1024)])
        dx=np.pi/2*da[:,:8].copy()
        for j,(u,v) in enumerate(self.edges):
            q=np.pi/2*da[:,8+j];dx[:,u]+=q*x[:,v];dx[:,v]+=q*x[:,u]
        return dx,da.sum(0)

class MixedCoherentFeatures(CoherentAmplitudeFeatures):
    """Fixed 23-channel mixture selected from quantum and classical dictionaries."""
    def __init__(self,features,*,edges=EDGES,library=None):
        self.edges=tuple(edges);self.mode='mixed';self.observables=tuple(features)
        self.left=np.array([i for i,j in edges]);self.right=np.array([j for i,j in edges])
        polys=[]
        for kind,body in features:
            if kind=='q':polys.append(pauli_poly(tuple(body),edges))
            elif kind=='c':polys.append({tuple(body):1})
            else:raise ValueError('feature channel')
        self.plan=PhaseProductDAG(plan_from_polys(polys,features),library)

class AugmentedPhaseFeatures:
    """Residual feature channels sharing the original hidden and offset angles."""
    def __init__(self,base,residual):self.base=base;self.residual=residual
    def features(self,x,theta):return np.concatenate((self.base.features(x,theta),self.residual.features(x,theta)),axis=1)
    def joint_gradient(self,x,theta,upstream):
        dx,dt=self.base.joint_gradient(x,theta,upstream[:,:23]);rx,rt=self.residual.joint_gradient(x,theta,upstream[:,23:]);return dx+rx,dt+rt

class ChunkedDictionaryFeatures:
    """Bounded feature dictionaries; separate native chunks, shared derivatives."""
    def __init__(self,features,*,edges=EDGES,mode='entangled',library=None,chunk=24):
        self.features_list=tuple(features);self.engines=[];self.sizes=[]
        for i in range(0,len(features),chunk):
            f=features[i:i+chunk];self.sizes.append(len(f));self.engines.append(MixedCoherentFeatures(f,edges=edges,library=library) if mode=='mixed' else CoherentAmplitudeFeatures(f,edges=edges,mode=mode,library=library))
    def features(self,x,theta):return np.concatenate([e.features(x,theta) for e in self.engines],axis=1)
    def joint_gradient(self,x,theta,upstream):
        dx=np.zeros_like(x,float);dt=np.zeros_like(theta,float);j=0
        for e,n in zip(self.engines,self.sizes):
            a,b=e.joint_gradient(x,theta,upstream[:,j:j+n]);dx+=a;dt+=b;j+=n
        return dx,dt

def adaptive_poly(obs,edges=EDGES):
    """Product-state start plus trainable ZZ angle c_e=gamma_e*a_e.
    Variables b0..7, local phase a0..7, extra entangling phase c0..7.
    """
    x,z=obs;rows=[(z,(x&z).bit_count()%4,())]
    for k,(i,j) in enumerate(edges):
        m=(1<<i)|(1<<j)
        if not ((m&x).bit_count()&1):continue
        old=rows;index=2*(16+k);rows=[(v,p,f+(index+1,)) for v,p,f in old]+[(v^m,(p+3)%4,f+(index,)) for v,p,f in old]
    poly=defaultdict(int)
    for zz,s,f in rows:
        sg=(s-(x&zz).bit_count())%4
        if sg not in (0,2):raise ArithmeticError('Pauli phase')
        v=list(f)
        for i in range(8):
            a,b=(x>>i)&1,(zz>>i)&1
            if a:v.extend((2*i,2*(8+i)+int(not b)))
            elif b:v.append(2*i+1)
        poly[tuple(sorted(v))]+=1 if sg==0 else -1
    return {f:c for f,c in poly.items() if c}

class AdaptiveCoherenceFeatures:
    """Learn a bounded signed ZZ strength or matched local-only phase scaling."""
    def __init__(self,obs,edges=EDGES,*,library=None,mode='adaptive-entangled'):
        self.obs=tuple(obs);self.edges=tuple(edges);self.mode=mode;self.left=np.array([i for i,j in edges]);self.right=np.array([j for i,j in edges])
        if mode=='adaptive-entangled':
            p=plan_from_polys([adaptive_poly(o,edges) for o in obs],obs);p.angle_count=24;self.plan=PhaseProductDAG(p,library)
        elif mode=='adaptive-local':self.plan=compile_coherent(obs,edges,mode='product',library=library)
        else:raise ValueError('adaptive control')
    def angles(self,x,theta,raw):
        a=np.empty((len(x),16));a[:,:8]=np.pi/2*x+theta[:8];a[:,8:]=np.pi/2*x[:,self.left]*x[:,self.right]+theta[8:]
        strength=np.tanh(raw)
        if self.mode=='adaptive-entangled':return np.concatenate((a,a[:,8:]*strength),axis=1),a,strength
        scaled=a.copy();scaled[:,8:]*=1+strength
        return scaled,a,strength
    def features_with_parameters(self,x,theta,raw):
        a,_,_=self.angles(x,theta,raw);return np.concatenate([self.plan.evaluate(a[i:i+1024]) for i in range(0,len(a),1024)])
    def gradient_with_parameters(self,x,theta,raw,upstream):
        a,base,strength=self.angles(x,theta,raw)
        da=np.concatenate([self.plan.evaluate(a[i:i+1024],upstream[i:i+1024])[1] for i in range(0,len(a),1024)])
        if self.mode=='adaptive-entangled':
            dz=da[:,:16].copy();dz[:,8:]+=da[:,16:]*strength;dg=(da[:,16:]*base[:,8:]).sum(0)*(1-strength*strength)
        else:
            dz=da.copy();dz[:,8:]*=1+strength;dg=(da[:,8:]*base[:,8:]).sum(0)*(1-strength*strength)
        dx=np.pi/2*dz[:,:8].copy()
        for k,(i,j) in enumerate(self.edges):
            q=np.pi/2*dz[:,8+k];dx[:,i]+=q*x[:,j];dx[:,j]+=q*x[:,i]
        return dx,dz.sum(0),dg

class AdaptiveAugmentedPhase:
    def __init__(self,base,residual):self.base=base;self.residual=residual
    def features_with_parameters(self,x,theta,raw):
        return np.concatenate((self.base.features(x,theta),self.residual.features_with_parameters(x,theta,raw)),axis=1)
    def gradient_with_parameters(self,x,theta,raw,upstream):
        dx,dt=self.base.joint_gradient(x,theta,upstream[:,:23]);rx,rt,rg=self.residual.gradient_with_parameters(x,theta,raw,upstream[:,23:]);return dx+rx,dt+rt,rg
