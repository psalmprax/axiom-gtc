"""Opt-in code-aware simulation of the unequal-block 64-data/one-logical QEC.

This is exact in the Pauli frame, numerical in complex logical amplitudes. It
represents a single syndrome sector (not arbitrary superpositions of different
syndromes), supports abstract logical unitaries and ideal Pauli recovery, and
materializes the physical state as MPS without replaying the encoder. It does
not simulate arbitrary physical gates, realistic syndrome extraction or hardware.
"""
from fractions import Fraction
import math
import numpy as np
from .mps import MatrixProductState

WINNER_BLOCKS=(9,9,9,9,9,9,10)
SOURCE_QEC_HEAD='c81af34a702ba97c4336537f7873c98cae6c11cc'
PX=Fraction(1,1000);PZ=Fraction(1,10000)

class CodeSector:
    """One logical amplitude pair plus two unsigned Pauli masks and a sign."""
    def __init__(self,state=(1,0),*,lengths=WINNER_BLOCKS):
        lengths=tuple(lengths)
        if not 2<=len(lengths)<=15 or any(type(m) is not int or m<2 for m in lengths) or sum(lengths)>64:raise ValueError('block domain')
        a=np.array(state,dtype=np.complex128)
        if a.shape!=(2,) or not np.isfinite(a).all() or abs(float(np.vdot(a,a).real)-1)>1e-12:raise ValueError('normalized logical state required')
        self.lengths=lengths;self.n=sum(lengths);self.state=a;self.x=0;self.z=0;self.sign=1
        self.blocks=[];start=0
        for m in lengths:self.blocks.append(tuple(range(start,start+m)));start+=m
        self.block_masks=tuple(sum(1<<q for q in b) for b in self.blocks)
        self.zz=tuple((1<<a)|(1<<b) for block in self.blocks for a,b in zip(block,block[1:]))
        self.xx=tuple(a|b for a,b in zip(self.block_masks,self.block_masks[1:]))
        self._odds=tuple((1-(1-2*PZ)**m)/2 for m in lengths)
    def _mask(self,x):
        if type(x) is not int or not 0<=x<1<<self.n:raise ValueError('Pauli mask range')
    def pauli(self,x=0,z=0):
        """Apply X^x Z^z (Y may differ by global phase), preserve product sign."""
        self._mask(x);self._mask(z)
        if (z&self.x).bit_count()%2:self.sign*=-1
        self.x^=x;self.z^=z;return self
    def syndrome(self):
        return tuple((self.x&m).bit_count()%2 for m in self.zz),tuple((self.z&m).bit_count()%2 for m in self.xx)
    def correction(self,syndrome):
        zsyn,xsyn=syndrome
        if len(zsyn)!=len(self.zz) or len(xsyn)!=len(self.xx) or any(type(b) is not int or b not in (0,1) for b in (*zsyn,*xsyn)):raise ValueError('syndrome domain')
        ix=0;x=z=0
        for b in self.blocks:
            values=[0]
            for _ in b[1:]:values.append(values[-1]^zsyn[ix]);ix+=1
            if 2*sum(values)>len(b):values=[1-v for v in values]
            x|=sum(v<<q for v,q in zip(values,b))
        parity=[0]
        for v in xsyn:parity.append(parity[-1]^v)
        other=[1-v for v in parity]
        mass=lambda p:math.prod(q if v else 1-q for v,q in zip(p,self._odds))
        if mass(other)>mass(parity):parity=other
        z=sum(v<<b[0] for v,b in zip(parity,self.blocks))
        return x,z
    def canonicalize(self):
        """Absorb a zero-syndrome frame, including an undetected logical error."""
        if any(self.syndrome()[0]+self.syndrome()[1]):raise ValueError('pending nonzero syndrome')
        a=sum(bool(self.x&m) for m in self.block_masks)%2
        k=(self.z&self.block_masks[0]).bit_count()%2
        # X^x Z^z acts as logical Z^a X^k under the cat-state convention.
        if k:self.state=self.state[::-1].copy()
        if a:self.state[1]*=-1
        self.state*=self.sign;self.x=self.z=0;self.sign=1
        return self
    def correct(self):
        """Ideal syndrome, ML correction, then retain possible residual logical Pauli."""
        syn=self.syndrome();x,z=self.correction(syn);self.pauli(x,z).canonicalize();return syn
    def logical(self,u):
        """Apply an abstract logical 2x2 unitary; physical gates are not accepted."""
        u=np.asarray(u,dtype=complex)
        if u.shape!=(2,2) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(2),rtol=0,atol=1e-12):raise ValueError('logical unitary required')
        self.canonicalize();self.state=u@self.state;return self
    def materialize(self):
        """Build exact analytic tensor cores in the physical site order, without SVD."""
        cores=[];r=len(self.lengths);rt=math.sqrt(.5);alpha,beta=self.state
        # Sign of Pauli framing is carried on the first core.
        for j,m in enumerate(self.lengths):
            if j==0:
                # The only reachable (parity,b) pairs at first block are (0,0),(1,1).
                c=np.zeros((1,2,2),complex)
                for b in (0,1):c[0,b,b]=rt
                cores.append(c)
                for _ in range(m-1):
                    c=np.zeros((2,2,2),complex)
                    for b in (0,1):c[b,b,b]=1
                    cores.append(c)
            elif j==r-1:
                # At the last block incorporate the final parity amplitude at entry.
                c=np.zeros((2,2,2),complex)
                for p in (0,1):
                    for b in (0,1):c[p,b,b]=rt*(alpha+(-1)**(p^b)*beta)
                cores.append(c)
                for _ in range(m-2):
                    c=np.zeros((2,2,2),complex)
                    for b in (0,1):c[b,b,b]=1
                    cores.append(c)
                c=np.zeros((2,2,1),complex)
                for b in (0,1):c[b,b,0]=1
                cores.append(c)
            else:
                c=np.zeros((2,2,4),complex)
                for p in (0,1):
                    for b in (0,1):c[p,b,2*(p^b)+b]=rt
                cores.append(c)
                for _ in range(m-2):
                    c=np.zeros((4,2,4),complex)
                    for p in (0,1):
                        for b in (0,1):c[2*p+b,b,2*p+b]=1
                    cores.append(c)
                c=np.zeros((4,2,2),complex)
                for p in (0,1):
                    for b in (0,1):c[2*p+b,b,p]=1
                cores.append(c)
        assert len(cores)==self.n
        for i,c in enumerate(cores):
            if self.z>>i&1:c[:,1,:]*=-1
            if self.x>>i&1:cores[i]=c[:,::-1,:].copy()
        cores[0]*=self.sign
        mps=MatrixProductState(self.n,max_bond=4,max_steps=4096)
        # Explicit validated core construction; avoid expensive encoder replay.
        mps._cores=cores
        return mps
    def amplitude(self,index):
        """One physical bitstring amplitude, evaluated independently of MPS layout.

        Site zero is the MSB in the external computational-basis index, matching
        MatrixProductState.statevector(). Frame masks use LSB site numbering.
        """
        if type(index) is not int or not 0<=index<1<<self.n:raise ValueError('index domain')
        sitebits=int(f'{index:0{self.n}b}'[::-1],2)^self.x
        parity=0
        for m in self.block_masks:
            q=sitebits&m
            if q not in (0,m):return 0j
            parity^=int(bool(q))
        sign=self.sign*(-1)**((self.z&sitebits).bit_count()%2)
        return sign*(self.state[0]+(-1)**parity*self.state[1])*2**(-len(self.lengths)/2)
