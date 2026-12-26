"""Research-only 8-qubit variational next-character feature circuit.

The existing MPS backend provides an independently routed scalar reference;
training uses a new bounded batched numerical statevector path for this circuit.
No protected CSS sector is repurposed as an unrestricted multi-logical qubit state.
"""
import math
import numpy as np
from .mps import MatrixProductState

QUBITS=8
VOCAB=27
FEATURES=23
ANGLES=16
MAX_BATCH=1024


def context_features(context):
    """Two discrete character IDs -> eight fixed sinusoidal features shared by MLP."""
    c=np.asarray(context)
    if c.ndim!=2 or c.shape[1]!=2 or not np.issubdtype(c.dtype,np.integer) or np.any(c<0) or np.any(c>=VOCAB):raise ValueError('two character IDs required')
    phi=2*np.pi*c/VOCAB
    return np.stack((np.sin(phi),np.cos(phi),np.sin(2*phi),np.cos(2*phi)),axis=-1).reshape(len(c),QUBITS)


class QuantumFeatures:
    def __init__(self):
        n=QUBITS;v=np.arange(1<<n,dtype=np.intp)
        self.z=np.stack([1-2*((v>>(n-1-q))&1) for q in range(n)],axis=1).astype(float)
        self.zz=self.z[:,:-1]*self.z[:,1:]
        self.diagonal=np.concatenate((self.z,self.zz),axis=1)
        self.flip=[v^(1<<(n-1-q)) for q in range(n)]
        self.cnot=[]
        for q in range(n-1):
            target=1<<(n-2-q);control=(v>>(n-1-q))&1
            self.cnot.append(v^(control*target))

    @staticmethod
    def _domain(x,theta):
        x=np.asarray(x,float);theta=np.asarray(theta,float)
        if x.ndim!=2 or x.shape[1]!=QUBITS or not 1<=len(x)<=MAX_BATCH or not np.isfinite(x).all() or theta.shape!=(ANGLES,) or not np.isfinite(theta).all():raise ValueError('circuit batch/angle domain')
        return x,theta

    @staticmethod
    def _ry(state,q,angle):
        view=state.reshape(len(state),1<<q,2,-1)
        a=view[:,:,0,:].copy();b=view[:,:,1,:].copy()
        c=np.cos(angle/2);s=np.sin(angle/2)
        if np.ndim(c):c=c[:,None,None];s=s[:,None,None]
        view[:,:,0,:]=c*a-s*b;view[:,:,1,:]=s*a+c*b

    def state(self,x,theta):
        x,theta=self._domain(x,theta);s=np.zeros((len(x),1<<QUBITS),float);s[:,0]=1
        for q in range(QUBITS):self._ry(s,q,np.pi*x[:,q]/2)
        # Two trainable RY layers separated and followed by nearest-neighbor entanglers.
        for layer in range(2):
            for q in range(QUBITS):self._ry(s,q,theta[layer*QUBITS+q])
            for q in range(layer%2,QUBITS-1,2):s=s[:,self.cnot[q]].copy()
            for q in range(1-layer%2,QUBITS-1,2):s=s[:,self.cnot[q]].copy()
        return s

    def features(self,x,theta,readout_noise=0.):
        """Ideal exact expectations; optional local independent bit-flip readout attenuation.

        This is a declared measurement-noise sensitivity proxy only, not gate or
        dynamical decoherence, finite sampling or physical QEC simulation.
        """
        if not isinstance(readout_noise,(int,float)) or not math.isfinite(readout_noise) or not 0<=readout_noise<=.5:raise ValueError('readout noise range')
        s=self.state(x,theta);diag=(s*s)@self.diagonal
        flip=np.stack([np.sum(s*s[:,p],axis=1) for p in self.flip],axis=1)
        out=np.concatenate((diag,flip),axis=1)
        if readout_noise:
            attenuation=1-2*readout_noise;out[:,:QUBITS]*=attenuation;out[:,QUBITS:2*QUBITS-1]*=attenuation**2;out[:,2*QUBITS-1:]*=attenuation
        return out

    def shift_gradient(self,x,theta,upstream):
        """Exact parameter-shift derivative of these expectation features."""
        x,theta=self._domain(x,theta);upstream=np.asarray(upstream,float)
        if upstream.shape!=(len(x),FEATURES) or not np.isfinite(upstream).all():raise ValueError('upstream shape')
        grad=np.empty(ANGLES)
        for p in range(ANGLES):
            shifted=theta.copy();shifted[p]+=np.pi/2;a=self.features(x,shifted)
            shifted[p]-=np.pi;b=self.features(x,shifted)
            grad[p]=.5*np.sum(upstream*(a-b))
        return grad


def mps_state_reference(x,theta):
    """Actual AXIOM-GTC MPS, no truncation for 8-qubit state (max bond 16)."""
    x,theta=QuantumFeatures._domain(np.asarray(x)[None,:],theta);x=x[0]
    m=MatrixProductState(QUBITS,max_bond=16,max_steps=128)
    def ry(t):
        c,s=np.cos(t/2),np.sin(t/2);return np.array([[c,-s],[s,c]],complex)
    cx=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
    for q in range(QUBITS):m.one(q,ry(np.pi*x[q]/2))
    for layer in range(2):
        for q in range(QUBITS):m.one(q,ry(theta[layer*QUBITS+q]))
        for q in range(layer%2,QUBITS-1,2):m.two(q,cx)
        for q in range(1-layer%2,QUBITS-1,2):m.two(q,cx)
    return m.statevector(),m.stored_amplitudes,m.discarded_norm_sum
