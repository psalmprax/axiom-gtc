"""Exact discovery of signed Sylvester-Hadamard butterfly transforms."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ButterflyCertificate:
    row_signs:tuple
    column_signs:tuple
    def verify(self,w):
        import numpy as np
        n=len(self.row_signs)
        if type(w) is not np.ndarray or w.dtype!=np.int8 or w.shape!=(n,n) or not 2<=n<=1024 or n&(n-1) or type(self.row_signs) is not tuple or type(self.column_signs) is not tuple or len(self.column_signs)!=n or any(type(v) is not int or v not in (-1,1) for v in self.row_signs+self.column_signs):return False
        return all(int(w[i,j])==self.row_signs[i]*self.column_signs[j]*(-1 if (i&j).bit_count()%2 else 1) for i in range(n) for j in range(n))
    @property
    def addition_count(self):
        n=len(self.row_signs);return n*(n.bit_length()-1)
    def apply(self,x):
        n=len(self.row_signs)
        if type(x) not in (tuple,list) or len(x)!=n or any(type(v) is not int or v.bit_length()>64 for v in x):raise ValueError('butterfly input')
        z=[v*s for v,s in zip(x,self.column_signs)];h=1
        while h<n:
            for j in range(0,n,2*h):
                for i in range(j,j+h):
                    a,b=z[i],z[i+h];z[i]=a+b;z[i+h]=a-b
            h*=2
        return tuple(v*s for v,s in zip(z,self.row_signs))

def discover_butterfly(w):
    import numpy as np
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or w.shape[0]!=w.shape[1] or not 2<=w.shape[0]<=1024 or w.shape[0]&(w.shape[0]-1):raise ValueError('butterfly domain')
    p=ButterflyCertificate(tuple(map(int,w[:,0])),tuple(int(x)*int(w[0,0]) for x in w[0]))
    return p if p.verify(w) else None
