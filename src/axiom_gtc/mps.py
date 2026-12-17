"""Bounded matrix-product-state simulation of nearest-neighbor circuits.

Numerical SVD truncation is optional. Canonicalization makes discarded singular
values a local state-norm error estimate; floating roundoff is not certified.
"""
import numpy as np
import math

class MatrixProductState:
    def __init__(self,qubits,*,max_bond=64,max_steps=512):
        if any(type(x) is not int for x in (qubits,max_bond,max_steps)) or not 2<=qubits<=64 or not 1<=max_bond<=128 or not 1<=max_steps<=4096:raise ValueError('MPS budget')
        self.n=qubits;self.max_bond=max_bond;self.max_steps=max_steps;self.steps=0;self.discarded_norm_sum=0.
        self._cores=[np.array([[[1.],[0.]]],dtype=np.complex128) for _ in range(qubits)]
    @property
    def stored_amplitudes(self):return sum(c.size for c in self._cores)
    @property
    def max_actual_bond(self):return max(c.shape[2] for c in self._cores)
    def _gate(self,g,d,i):
        if self.steps>=self.max_steps or type(i) is not int or not 0<=i<=self.n-(1 if d==2 else 2) or not isinstance(g,np.ndarray) or g.shape!=(d,d) or not np.isfinite(g).all() or not np.allclose(g.conj().T@g,np.eye(d),rtol=1e-12,atol=1e-12):raise ValueError('unitary gate domain')
        return g.astype(np.complex128)
    def one(self,i,g):
        g=self._gate(g,2,i);self._cores[i]=np.einsum('ab,lbr->lar',g,self._cores[i]);self.steps+=1;return self
    def two(self,i,g):
        g=self._gate(g,4,i);c=self._cores
        # Left/right QR sweeps put the active two-site pair in mixed canonical form.
        for j in range(i):
            l,_,r=c[j].shape;q,R=np.linalg.qr(c[j].reshape(l*2,r),mode='reduced')
            c[j]=q.reshape(l,2,q.shape[1]);c[j+1]=np.einsum('ab,bsr->asr',R,c[j+1])
        for j in range(self.n-1,i+1,-1):
            l,_,r=c[j].shape;q,R=np.linalg.qr(c[j].reshape(l,2*r).T,mode='reduced')
            c[j]=q.T.reshape(q.shape[1],2,r);c[j-1]=np.einsum('lsb,ba->lsa',c[j-1],R.T)
        l=c[i].shape[0];r=c[i+1].shape[-1]
        theta=np.einsum('lsa,atr->lstr',c[i],c[i+1]).reshape(l,4,r)
        theta=np.einsum('ab,lbr->lar',g,theta).reshape(2*l,2*r)
        u,s,v=np.linalg.svd(theta,full_matrices=False)
        # Keep all numerical directions unless the caller-imposed cap truncates.
        k=min(len(s),self.max_bond);self.discarded_norm_sum+=float(np.linalg.norm(s[k:]))
        c[i]=u[:,:k].reshape(l,2,k);c[i+1]=(s[:k,None]*v[:k]).reshape(k,2,r)
        self.steps+=1;return self
    def norm_squared(self):
        env=np.ones((1,1),np.complex128)
        for c in self._cores:env=np.einsum('ab,asr,bst->rt',env,c,c.conj(),optimize=True)
        return float(env[0,0].real)
    def statevector(self):
        if self.n>16:raise ValueError('dense output budget')
        t=self._cores[0]
        for c in self._cores[1:]:t=np.tensordot(t,c,axes=(-1,0))
        return t.reshape(-1)

    def expectation_product(self,operators):
        """Contract local observables without dense state materialization."""
        if type(operators) is not dict or any(type(i) is not int or not 0<=i<self.n or not isinstance(g,np.ndarray) or g.shape!=(2,2) or not np.isfinite(g).all() for i,g in operators.items()):raise ValueError('observable domain')
        env=np.ones((1,1),np.complex128)
        for i,c in enumerate(self._cores):
            g=operators.get(i,np.eye(2))
            env=np.einsum('ab,asr,ts,btu->ru',env,c,g,c.conj(),optimize=True)
        return complex(env[0,0])

    def distant_two(self,i,j,g):
        """Route arbitrary two-site gates with nearest-neighbor swaps.
        The accumulated truncation estimate includes routing swaps.
        """
        if type(i) is not int or type(j) is not int or not 0<=i<j<self.n or self.steps+2*(j-i-1)+1>self.max_steps:raise ValueError('routing budget')
        if not isinstance(g,np.ndarray) or g.shape!=(4,4) or not np.isfinite(g).all() or not np.allclose(g.conj().T@g,np.eye(4),rtol=1e-12,atol=1e-12):raise ValueError('unitary gate')
        swap=np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]],np.complex128)
        for k in range(j-1,i,-1):self.two(k,swap)
        self.two(i,g)
        for k in range(i+1,j):self.two(k,swap)
        return self
