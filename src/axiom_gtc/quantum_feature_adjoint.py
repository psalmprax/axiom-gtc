"""Opt-in reverse-mode gradient for the real RY/CNOT quantum feature circuit.

This uses reversible numerical state evolution, not a physical quantum
gradient oracle. Gradient is cross-checked against exact parameter shifts.
"""
import numpy as np
from .quantum_next_token import QuantumFeatures,QUBITS,FEATURES,ANGLES


class AdjointQuantumFeatures(QuantumFeatures):
    def shift_gradient(self,x,theta,upstream):
        """Compatible API; compute all angle gradients in one reverse sweep."""
        x,theta=self._domain(x,theta);upstream=np.asarray(upstream,float)
        if upstream.shape!=(len(x),FEATURES) or not np.isfinite(upstream).all():
            raise ValueError("upstream shape")
        state=self.state(x,theta)
        adjoint=2*state*(upstream[:,:2*QUBITS-1]@self.diagonal.T)
        for q,p in enumerate(self.flip):
            adjoint+=2*upstream[:,2*QUBITS-1+q,None]*state[:,p]
        grad=np.empty(ANGLES)
        for layer in (1,0):
            order=list(range(layer%2,QUBITS-1,2))+list(range(1-layer%2,QUBITS-1,2))
            for q in reversed(order):
                p=self.cnot[q]
                state=state[:,p].copy();adjoint=adjoint[:,p].copy()
            for q in reversed(range(QUBITS)):
                # d RY(theta)/d theta = J RY(theta)/2.
                v=state.reshape(len(state),1<<q,2,-1)
                a=adjoint.reshape(len(state),1<<q,2,-1)
                grad[layer*QUBITS+q]=.5*np.sum(a[:,:,1,:]*v[:,:,0,:]-a[:,:,0,:]*v[:,:,1,:])
                self._ry(state,q,-theta[layer*QUBITS+q])
                self._ry(adjoint,q,-theta[layer*QUBITS+q])
        return grad
