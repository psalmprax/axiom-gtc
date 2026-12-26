"""Research bridge: ideal recovery around the abstract language-model circuit.

No encoding/decoding gadgets, noisy gates, ancilla measurements, threshold,
or physical runtime are implied. Faults are injected on allocated data masks.
"""
import numpy as np
from .highrate_css64 import highrate_css64
from .multi_css_sector import MultiCSSSector, MultiCSSDecoder
from .quantum_next_token import QuantumFeatures,QUBITS,ANGLES,FEATURES


class EncodedQuantumFeatures:
    def __init__(self):
        self.code=highrate_css64()
        self.decoder=MultiCSSDecoder(self.code,3,3)
        self.reference=QuantumFeatures()

    def state(self,x,theta,*,rng=None,component_weight=1,logical_control=None):
        x,theta=self.reference._domain(np.asarray(x)[None,:],theta);x=x[0]
        if type(component_weight) is not int or not 0<=component_weight<=3:
            raise ValueError("supported injection weights 0..3")
        q=MultiCSSSector(self.code)
        # QuantumFeatures convention is site 0 MSB; this code uses site 0 LSB.
        def step(u,sites):
            q.logical(u,sites)
            if rng is not None and component_weight:
                a,b=(sum(1<<int(i) for i in rng.choice(64,component_weight,replace=False)) for _ in range(2))
                q.pauli(a,b)
                if q.correct(self.decoder) is None:
                    raise RuntimeError("decoder unexpectedly abstained")
        def ry(a):
            c,s=np.cos(a/2),np.sin(a/2)
            return np.array([[c,-s],[s,c]],complex)
        cx=np.eye(4)[[0,3,2,1]]
        for j in range(QUBITS):
            step(ry(np.pi*x[j]/2),(QUBITS-1-j,))
        for layer in range(2):
            for j in range(QUBITS):
                step(ry(theta[layer*QUBITS+j]),(QUBITS-1-j,))
            for start in (layer%2,1-layer%2):
                for j in range(start,QUBITS-1,2):
                    step(cx,(QUBITS-1-j,QUBITS-2-j))
        if logical_control is not None:
            site,kind=logical_control
            if type(site) is not int or not 0<=site<QUBITS or kind not in ("X","Z"):
                raise ValueError("logical control")
            q.pauli(self.code.lx[site] if kind=="X" else 0,self.code.lz[site] if kind=="Z" else 0)
            q.correct(self.decoder)
        if np.any(q.state[1<<QUBITS:]!=0):
            raise RuntimeError("inactive logical qubits populated")
        return q.state[:1<<QUBITS].copy()

    def features(self,x,theta,**opts):
        v=self.state(x,theta,**opts)
        diag=(abs(v)**2)@self.reference.diagonal
        flip=np.array([np.vdot(v,v[p]).real for p in self.reference.flip])
        return np.concatenate((diag,flip))
