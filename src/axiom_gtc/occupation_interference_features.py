"""Finite occupation-space coherent residual features; fixed geometry pilot."""
import itertools
import numpy as np
from .proof_guided_geometry import occupations,symmetric_power,occupation_dimension
from .continuum_phase_features import EDGES


def _basis(n,d,count):
    """Fixed discrete polynomial directions on occupation coordinates."""
    points=np.array(occupations(n,d),float)[:,:d-1]/n
    size=len(points);q=[np.ones(size)/np.sqrt(size)]
    for degree in range(1,n+1):
        for exps in itertools.product(range(degree+1),repeat=d-1):
            if sum(exps)!=degree:continue
            v=np.prod(points**np.array(exps),axis=1)
            for _ in range(2):
                for b in q:v-=b*np.dot(b,v)
            norm=np.linalg.norm(v)
            if norm>1e-8:
                q.append(v/norm)
                if len(q)==count+1:return np.stack(q[1:],axis=1)*np.sqrt(size)
    raise ValueError("insufficient stable occupation directions")


class OccupationInterferenceFeatures:
    """Feature map using |Sym^n> representations, exact structural dimension."""
    def __init__(self,n,d):
        self.n,self.d=n,d;self.dimension=occupation_dimension(n,d)
        if not 13<=self.dimension<=100:raise ValueError("pilot chart dimension outside 13..100")
        f=np.exp(2j*np.pi*np.arange(d)[:,None]*np.arange(d)[None,:]/d)/np.sqrt(d)
        self.u=symmetric_power(f,n);self.init=self.u[:,0]
        self.g1=_basis(n,d,12)[:,:8]
        self.g2=_basis(n,d,12)[:,4:12]
        self.diag=_basis(n,d,12)
        self.diag/=np.max(abs(self.diag),axis=0)
        # 12 bounded occupation contrasts, 11 adjacent coherence observables.
        self.pairs=tuple((i,i+1,i%2) for i in range(11))
        self.left=np.array([i for i,j in EDGES]);self.right=np.array([j for i,j in EDGES])

    def angles(self,x,theta):
        x=np.asarray(x,float);theta=np.asarray(theta,float)
        if x.ndim!=2 or x.shape[1]!=8 or theta.shape!=(16,) or not np.isfinite(x).all() or not np.isfinite(theta).all():
            raise ValueError("invalid input angles")
        return np.concatenate((np.pi/2*x+theta[:8],np.pi/2*x[:,self.left]*x[:,self.right]+theta[8:]),axis=1)

    def _forward(self,a):
        ph1=np.exp(1j*(a[:,:8]@self.g1.T))
        s1=ph1*self.init
        z=s1@self.u.T
        ph2=np.exp(1j*(a[:,8:]@self.g2.T))
        s2=z*ph2
        y=s2@self.u.conj()
        result=np.empty((len(a),23))
        result[:,:12]=abs(y)**2@self.diag
        for k,(i,j,imag) in enumerate(self.pairs):
            c=2*y[:,i].conj()*y[:,j];result[:,12+k]=c.imag if imag else c.real
        return result,(s1,ph1,s2,ph2,y)

    def features(self,x,theta):
        return self._forward(self.angles(x,theta))[0]

    def joint_gradient(self,x,theta,upstream):
        a=self.angles(x,theta);out,cache=self._forward(a)
        s1,ph1,s2,ph2,y=cache;up=np.asarray(upstream,float)
        if up.shape!=out.shape:raise ValueError("upstream shape")
        gy=2*y*(up[:,:12]@self.diag.T)
        for k,(i,j,imag) in enumerate(self.pairs):
            weight=2*up[:,12+k]
            gy[:,i]+=weight*y[:,j]*(-1j if imag else 1)
            gy[:,j]+=weight*y[:,i]*(1j if imag else 1)
        gs2=gy@self.u.T
        da2=np.real(gs2.conj()*(1j*s2))@self.g2
        gs1=(gs2*ph2.conj())@self.u.conj()
        da1=np.real(gs1.conj()*(1j*s1))@self.g1
        da=np.concatenate((da1,da2),axis=1)
        dx=np.pi/2*da[:,:8].copy()
        for j,(u,v) in enumerate(EDGES):
            val=np.pi/2*da[:,8+j];dx[:,u]+=val*x[:,v];dx[:,v]+=val*x[:,u]
        return dx,da.sum(0)
