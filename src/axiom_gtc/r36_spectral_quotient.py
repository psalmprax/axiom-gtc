"""Exact translation-invariant quotient of sparse finite characters."""
import numpy as np
from .r36_hidden_fourier import HiddenFourierChart,cyclotomic,_divide

class SpectralQuotient:
    def __init__(self,m,n,modes,weights):
        if type(m) is not int or not 2<=m<=64 or type(n) is not int or not 1<=n<=128:raise ValueError("bounded modulus/sites")
        if len(modes)!=len(weights) or len(modes)>128:raise ValueError("frequency budget")
        terms={}
        for k,w in zip(modes,weights):
            a=np.asarray(k)
            if a.shape!=(n,) or not np.issubdtype(a.dtype,np.integer) or not isinstance(w,(int,np.integer)) or abs(int(w))>10**9:
                raise ValueError("integer spectrum required")
            key=tuple(int(x%m) for x in a);terms[key]=terms.get(key,0)+int(w)
        terms={k:w for k,w in terms.items() if w}
        self.m,self.n=m,n
        self.modes=np.array(list(terms),np.int64).reshape(-1,n)
        self.weights=np.array(list(terms.values()),np.int64)
        self.chart=HiddenFourierChart(m,n,self.modes,[(np.zeros(n,np.int64),1)])
        self.period_count=self.chart.support_size;self.quotient_count=self.chart.subgroup_size
        self.projectors=[];self.expansion=[];self.radices=[]
        for w in self.chart.factors:
            q=w.modulus;r=len(w.pivots)
            self.projectors.append(w.right_inverse[:r].T.copy())
            self.expansion.append((self.modes@w.right%q)[:,:r].copy())
            self.radices.append(np.array([q//p for p in w.pivots],np.int64))
        self.quotient_coordinates=sum(len(x) for x in self.radices)
        self.packed_coordinates=max(map(len,self.radices))
        strides=np.ones(self.packed_coordinates,np.int64);self.strides=[]
        for r in self.radices:
            self.strides.append(strides[:len(r)].copy())
            strides[:len(r)]*=r
        self.packed_radices=strides
        if int(np.prod(strides,dtype=object))!=self.quotient_count:
            raise ArithmeticError("packed quotient cardinality")

    def labels(self,inputs):
        inp=np.asarray(inputs)
        if inp.ndim!=2 or inp.shape[1]!=self.n or not np.issubdtype(inp.dtype,np.integer):raise ValueError("integer input batch")
        return np.concatenate([(inp%w.modulus)@p%r for w,p,r in zip(self.chart.factors,self.projectors,self.radices)],axis=1)

    def packed_labels(self,inputs):
        inp=np.asarray(inputs)
        if inp.ndim!=2 or inp.shape[1]!=self.n or not np.issubdtype(inp.dtype,np.integer):raise ValueError("integer input batch")
        packed=np.zeros((len(inp),self.packed_coordinates),np.int64)
        for w,p,r,stride in zip(self.chart.factors,self.projectors,self.radices,self.strides):
            packed[:,:len(r)]+=((inp%w.modulus)@p%r)*stride
        return packed

    def unpack(self,packed):
        a=np.asarray(packed)
        if a.ndim!=2 or a.shape[1]!=self.packed_coordinates or not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or np.any(a>=self.packed_radices):
            raise ValueError("invalid packed quotient label")
        return np.concatenate([(a[:,:len(r)]//stride)%r for r,stride in zip(self.radices,self.strides)],axis=1)

    def evaluate_packed(self,inputs):
        z=self.packed_labels(inputs);unique,inv=np.unique(z,axis=0,return_inverse=True)
        if self.packed_coordinates==0:unique=np.empty((1,0),np.int64);inv=np.zeros(len(z),np.int64)
        unpacked=self.unpack(unique)
        start=0;ph=np.zeros((len(unique),len(self.weights)),np.int64)
        for w,e,r,x in zip(self.chart.factors,self.chart.crt.idempotents,self.radices,self.expansion):
            k=len(r);ph+=e*(unpacked[:,start:start+k]@x.T%w.modulus);start+=k
        ph%=self.m
        return self._values_from_phases(ph,inv),len(unique)

    def _values_from_phases(self,phases,inv):
        # Exact cyclotomic remainders for distinct rows of phase exponents.
        coeff=np.zeros((len(phases),self.m),np.int64)
        if self.weights.size:
            np.add.at(coeff,(np.repeat(np.arange(len(phases)),len(self.weights)),phases.ravel()),
                      np.tile(self.weights,len(phases)))
        poly=cyclotomic(self.m);degree=len(poly)-1
        for k in range(self.m-1,degree-1,-1):
            # For m<=64 and <=128 terms bounded by 1e9, these exact integer
            # operations are well inside int64; the monic divisor is exact.
            coeff[:,k-degree:k+1]-=coeff[:,k,None]*np.array(poly,dtype=np.int64)
        return coeff[:,:degree][inv]

    def evaluate_quotient(self,inputs):
        z=self.labels(inputs)
        unique,inv=np.unique(z,axis=0,return_inverse=True)
        if self.quotient_coordinates==0:unique=np.empty((1,0),np.int64);inv=np.zeros(len(z),np.int64)
        start=0;ph=np.zeros((len(unique),len(self.weights)),np.int64)
        for w,e,r,x in zip(self.chart.factors,self.chart.crt.idempotents,self.radices,self.expansion):
            k=len(r);ph+=e*(unique[:,start:start+k]@x.T%w.modulus);start+=k
        ph%=self.m
        return self._values_from_phases(ph,inv),len(unique)

    def evaluate_direct(self,inputs):
        inp=np.asarray(inputs)
        if inp.ndim!=2 or inp.shape[1]!=self.n or not np.issubdtype(inp.dtype,np.integer):raise ValueError("integer input batch")
        phases=(inp%self.m)@self.modes.T%self.m
        unique,inv=np.unique(phases,axis=0,return_inverse=True)
        if not len(self.weights):unique=np.empty((1,0),np.int64);inv=np.zeros(len(inp),np.int64)
        return self._values_from_phases(unique,inv),len(unique)
