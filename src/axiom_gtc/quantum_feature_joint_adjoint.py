"""NumPy reference for exact input and gate-parameter adjoint derivatives."""
import numpy as np
from .quantum_next_token import QuantumFeatures,QUBITS,FEATURES,ANGLES

class JointAdjointQuantumFeatures(QuantumFeatures):
    def joint_gradient(self,x,theta,upstream):
        x,theta=self._domain(x,theta);upstream=np.asarray(upstream,float)
        if upstream.shape!=(len(x),FEATURES) or not np.isfinite(upstream).all():
            raise ValueError("upstream shape")
        state=self.state(x,theta)
        adjoint=2*state*(upstream[:,:2*QUBITS-1]@self.diagonal.T)
        for q,p in enumerate(self.flip):
            adjoint+=2*upstream[:,2*QUBITS-1+q,None]*state[:,p]
        grad=np.empty(ANGLES);dx=np.empty_like(x)
        for layer in (1,0):
            order=list(range(layer%2,QUBITS-1,2))+list(range(1-layer%2,QUBITS-1,2))
            for q in reversed(order):
                p=self.cnot[q];state=state[:,p].copy();adjoint=adjoint[:,p].copy()
            for q in reversed(range(QUBITS)):
                v=state.reshape(len(state),1<<q,2,-1);a=adjoint.reshape(len(state),1<<q,2,-1)
                g=.5*np.sum(a[:,:,1,:]*v[:,:,0,:]-a[:,:,0,:]*v[:,:,1,:],axis=(1,2))
                grad[layer*QUBITS+q]=g.sum()
                if layer==0:
                    # All initial RY input and trainable rotations on each site
                    # commute. The two derivatives differ by pi/2.
                    dx[:,q]=np.pi/2*g
                else:
                    self._ry(state,q,-theta[layer*QUBITS+q]);self._ry(adjoint,q,-theta[layer*QUBITS+q])
        return dx,grad

    def shift_gradient(self,x,theta,upstream):
        return self.joint_gradient(x,theta,upstream)[1]
