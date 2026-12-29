"""Exact coherent/classically-controlled residual interventions.

The four arms share angle map and readout slots. E=coherent CNOT;
C=CNOT then complete control dephasing; P=identity CNOT slot;
D=control dephasing alone. No claim that E-C isolates only entanglement.
"""
from collections import defaultdict
import numpy as np
from .coherent_amplitude_phase_r33 import plan_from_polys
from .continuum_phase_dag import PhaseProductDAG

MODES=('E','C','P','D')
def gates(edges,design):
    out=[]
    for j,(c,t) in enumerate(edges):
        if design=='zz':
            out.extend((('cx',c,t),('rot',0,1<<t,8+j),('cx',c,t)))
        elif design=='interleaved':
            out.extend((('cx',c,t),('rot',1<<t,1<<t,8+j)))
        else:raise ValueError('design')
    return out

def intervention_poly(obs,edges,design,mode,cap=20000):
    if mode not in MODES:raise ValueError('intervention mode')
    x,z=map(int,obs);rows=[(x,z,(x&z).bit_count()%4,())]
    for g in reversed(gates(edges,design)):
        if g[0]=='cx':
            c,t=g[1:];new=[]
            for x,z,p,f in rows:
                # The adjoint of CNOT followed by Z dephasing is
                # dephasing first, then conjugation by CNOT.
                if mode in ('C','D') and x&(1<<c):continue
                if mode in ('E','C'):
                    x^=(1<<t) if x&(1<<c) else 0
                    z^=(1<<c) if z&(1<<t) else 0
                new.append((x,z,p,f))
            rows=new;continue
        ax,az,j=g[1:];new=[]
        for x,z,p,f in rows:
            antic=((ax&z).bit_count()+(az&x).bit_count())&1
            if not antic:new.append((x,z,p,f));continue
            new.append((x,z,p,f+(2*j+1,)))
            # i A P in raw i^phase X^x Z^z convention.
            phase=(p+1+(ax&az).bit_count()+2*(az&x).bit_count())%4
            new.append((x^ax,z^az,phase,f+(2*j,)))
        rows=new
        if len(rows)>cap:raise ValueError('intervention polynomial cap')
    poly=defaultdict(int)
    for x,z,p,f in rows:
        sg=(p-(x&z).bit_count())%4
        if sg not in (0,2):raise ArithmeticError('non-Hermitian term')
        factors=list(f)
        for i in range(8):
            a,b=(x>>i)&1,(z>>i)&1
            if a:factors.extend((2*i,2*i+int(not b)))
            elif b:factors.append(2*i+1)
        poly[tuple(sorted(factors))]+=1 if sg==0 else -1
    return {f:c for f,c in poly.items() if c}

class CausalResidual:
    def __init__(self,observables,edges,design,mode,library=None,chunk=12):
        self.obs=tuple(tuple(map(int,o)) for o in observables);self.edges=tuple(tuple(map(int,e)) for e in edges)
        if len(self.edges)!=8:raise ValueError('eight edges required')
        self.design=design;self.mode=mode;self.left=np.array([i for i,j in self.edges]);self.right=np.array([j for i,j in self.edges])
        polys=[intervention_poly(o,self.edges,design,mode) for o in self.obs]
        self.zero_channels=sum(not p for p in polys);self.terms=sum(map(len,polys));self.plans=[];self.sizes=[]
        for i in range(0,len(polys),chunk):
            p=plan_from_polys(polys[i:i+chunk],self.obs[i:i+chunk]);self.sizes.append(len(p.observables))
            try:dag=PhaseProductDAG(p,library)
            except ValueError:dag=PhaseProductDAG(p)
            self.plans.append(dag)
    def angles(self,x,theta):
        x=np.asarray(x,float);theta=np.asarray(theta,float)
        if x.ndim!=2 or x.shape[1]!=8 or theta.shape!=(16,):raise ValueError('angle domain')
        a=np.empty((len(x),16));a[:,:8]=np.pi/2*x+theta[:8];a[:,8:]=np.pi/2*x[:,self.left]*x[:,self.right]+theta[8:]
        return a
    def features(self,x,theta):
        a=self.angles(x,theta)
        return np.concatenate([np.concatenate([p.evaluate(a[i:i+1024]) for i in range(0,len(a),1024)]) for p in self.plans],axis=1)
    def joint_gradient(self,x,theta,upstream):
        a=self.angles(x,theta);da=np.zeros_like(a);j=0
        for p,n in zip(self.plans,self.sizes):
            da+=np.concatenate([p.evaluate(a[i:i+1024],upstream[i:i+1024,j:j+n])[1] for i in range(0,len(a),1024)])
            j+=n
        dx=np.pi/2*da[:,:8].copy()
        for k,(u,v) in enumerate(self.edges):
            q=np.pi/2*da[:,8+k];dx[:,u]+=q*x[:,v];dx[:,v]+=q*x[:,u]
        return dx,da.sum(0)

def density_reference(angles,edges,design,mode):
    """Independent 256x256 density matrix channel simulation."""
    bits=np.arange(256,dtype=np.int64);psi=np.ones(256,dtype=complex)
    for i,b in enumerate(angles[:8]):
        one=np.array([np.cos(b/2)*np.exp(-.5j*b),np.sin(b/2)*np.exp(.5j*b)])
        psi*=one[(bits>>i)&1]
    rho=psi[:,None]*psi.conj()[None,:]
    for g in gates(edges,design):
        if g[0]=='cx':
            c,t=g[1:]
            if mode in ('E','C'):
                perm=bits^(((bits>>c)&1)<<t);rho=rho[np.ix_(perm,perm)]
            if mode in ('C','D'):
                z=(bits>>c)&1;rho*=z[:,None]==z[None,:]
        else:
            ax,az,j=g[1:];theta=angles[j]
            if ax==0:
                t=az.bit_length()-1;phase=np.exp(-.5j*theta*(1-2*((bits>>t)&1)));rho*=phase[:,None]*phase.conj()[None,:]
            else:
                t=ax.bit_length()-1;lo=bits[(bits&(1<<t))==0];hi=lo|(1<<t);c=np.cos(theta/2);s=np.sin(theta/2)
                r0=rho[lo,:].copy();r1=rho[hi,:].copy();rho[lo,:]=c*r0-s*r1;rho[hi,:]=s*r0+c*r1
                r0=rho[:,lo].copy();r1=rho[:,hi].copy();rho[:,lo]=c*r0-s*r1;rho[:,hi]=s*r0+c*r1
    return rho
def density_readout(rho,obs):
    bits=np.arange(256,dtype=np.int64)
    x,z=obs;phase=(1j)**((x&z).bit_count())*np.array([(-1)**((int(i)&z).bit_count()) for i in bits])
    v=np.sum(phase*rho[bits,bits^x]);assert abs(v.imag)<1e-10
    return float(v.real)

class ZZCoherenceDose:
    """Fixed retained control coherence in commuting CX-RZ-CX decomposition."""
    def __init__(self,coherent,eta):
        if coherent.design!='zz' or coherent.mode!='E' or not 0<=eta<=1:raise ValueError('dose domain')
        self.coherent=coherent;self.eta=float(eta)
        self.scales=np.array([eta**(2*sum(bool(x&(1<<c)) for c,t in coherent.edges)) for x,z in coherent.obs])
    def features(self,x,theta):return self.coherent.features(x,theta)*self.scales
    def joint_gradient(self,x,theta,upstream):return self.coherent.joint_gradient(x,theta,upstream*self.scales)

def zz_dose_density(angles,edges,eta):
    """Independent partial-dephasing density propagation."""
    bits=np.arange(256,dtype=np.int64);psi=np.ones(256,dtype=complex)
    for i,b in enumerate(angles[:8]):
        one=np.array([np.cos(b/2)*np.exp(-.5j*b),np.sin(b/2)*np.exp(.5j*b)])
        psi*=one[(bits>>i)&1]
    rho=psi[:,None]*psi.conj()[None,:]
    for g in gates(edges,'zz'):
        if g[0]=='cx':
            c,t=g[1:];perm=bits^(((bits>>c)&1)<<t);rho=rho[np.ix_(perm,perm)]
            z=(bits>>c)&1;rho*=np.where(z[:,None]==z[None,:],1.,eta)
        else:
            ax,az,j=g[1:];t=az.bit_length()-1;theta=angles[j];phase=np.exp(-.5j*theta*(1-2*((bits>>t)&1)));rho*=phase[:,None]*phase.conj()[None,:]
    return rho
