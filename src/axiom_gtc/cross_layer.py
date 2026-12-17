"""Exact cross-layer signed row dictionary and sparse/dense residual route."""
from dataclasses import dataclass
@dataclass(frozen=True)
class RowDictionary:
    rows:tuple
    codes:tuple
    width:int
    def verify(self,weights):
        import numpy as np
        if type(weights) is not tuple or len(weights)!=len(self.codes) or not 1<=self.width<=4096 or len(self.rows)>65536:return False
        for w,codes in zip(weights,self.codes):
            if type(w) is not np.ndarray or w.dtype!=np.int8 or w.shape!=(len(codes),self.width):return False
            for row,code in zip(w,codes):
                if type(code) is not int or not 1<=abs(code)<=len(self.rows):return False
                z=self.rows[abs(code)-1]
                if len(z)!=self.width or any(type(v) is not int or not -128<=v<=127 for v in z) or tuple(map(int,row))!=tuple((1 if code>0 else -1)*x for x in z):return False
        return True
    @property
    def logical_bytes(self):return len(self.rows)*self.width+4*sum(map(len,self.codes))
    def apply(self,x,layer):
        import numpy as np
        if type(layer) is not int or not 0<=layer<len(self.codes) or type(x) is not np.ndarray or x.dtype!=np.int64 or x.ndim!=2 or x.shape[1]!=self.width or not 1<=len(x)<=1024 or len(x)*len(self.rows)*self.width>100000000 or np.any(x>2**30) or np.any(x<-(2**30)):raise ValueError('dictionary input')
        codes=np.asarray(self.codes[layer],np.int64);d=np.asarray(self.rows,np.int64);y=x@d.T
        return y[:,abs(codes)-1]*np.sign(codes)
def discover_rows(weights):
    import numpy as np
    if type(weights) is not tuple or not 1<=len(weights)<=64 or any(type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not w.size or w.shape[1]!=weights[0].shape[1] for w in weights) or sum(w.size for w in weights)>4000000:raise ValueError('dictionary budget')
    rows=[];lookup={};codes=[]
    for w in weights:
        c=[]
        for row in w:
            z=tuple(map(int,row));neg=tuple(-x for x in z)
            if z in lookup:i=lookup[z]
            elif neg in lookup:i=-lookup[neg]
            else:rows.append(z);i=len(rows);lookup[z]=i
            c.append(i)
        codes.append(tuple(c))
    p=RowDictionary(tuple(rows),tuple(codes),weights[0].shape[1])
    return p if p.logical_bytes<sum(w.nbytes for w in weights) and p.verify(weights) else None

class SparseDense:
    """Exact integer row partition, sparse rows use coordinate gathers."""
    def __init__(self,w,threshold=.2):
        import numpy as np
        if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=1000000 or not 0<=threshold<=1:raise ValueError('matrix domain')
        self.n=w.shape[1];self.o=w.shape[0];self.sparse=[];self.dense_ids=[]
        for i,row in enumerate(w):
            ids=np.flatnonzero(row)
            if len(ids)<=threshold*self.n:self.sparse.append((i,ids,row[ids].astype(np.int64)))
            else:self.dense_ids.append(i)
        self.dense=w[self.dense_ids].astype(np.int64)
    def apply(self,x):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int64 or x.ndim!=2 or x.shape[1]!=self.n or not 1<=len(x)<=1024 or len(x)*self.n*self.o>100000000 or np.any(x>2**30) or np.any(x<-(2**30)) or self.n>1000000:raise ValueError('input domain')
        y=np.empty((len(x),self.o),np.int64)
        if self.dense_ids:y[:,self.dense_ids]=x@self.dense.T
        for i,ids,v in self.sparse:y[:,i]=x[:,ids]@v
        return y
