"""Opt-in bounded vectorized physical observations of multi-logical CSS sectors."""
import numpy as np
from .css_code_sector import byte_tables,parity
from .multi_css_sector import MultiCSSCode,MultiCSSSector

MAX_BATCH=1_000_000

def _tables(cols):
    return tuple(np.asarray(t,dtype=np.uint64) for t in byte_tables(cols))

def _xor_lookup(values,tables):
    out=np.zeros(values.shape,dtype=np.uint64)
    for j,t in enumerate(tables):
        out^=t[((values>>np.uint64(8*j))&np.uint64(255)).astype(np.intp)]
    return out

def _words(values,width):
    arr=np.asarray(values)
    if arr.ndim!=1 or not 1<=arr.size<=MAX_BATCH or arr.dtype.kind not in 'iu':
        raise ValueError("integer index vector required")
    if arr.dtype.kind=='i' and np.any(arr<0):
        raise ValueError("negative index")
    arr=arr.astype(np.uint64,copy=False)
    if width<64 and np.any(arr>=np.uint64(1<<width)):
        raise ValueError("index range")
    return arr

class MultiCSSBatch:
    """Bound to a code; accepts any matching sector and never materializes it."""
    def __init__(self,code):
        if not isinstance(code,MultiCSSCode):
            raise ValueError("multi-CSS code")
        self.code=code
        self._zt=tuple(np.asarray(t,np.uint64) for t in code._tabs[0])
        self._lt=tuple(np.asarray(t,np.uint64) for t in code._tabs[2])
        self._gt=_tables(code.sx+(() if len(code.sx)%8==0 else (0,)*(8-len(code.sx)%8)))
        self._bt=_tables(code.lx+(() if code.k%8==0 else (0,)*(8-code.k%8)))
        self._idx=np.arange(1<<code.k,dtype=np.uint64)
        self._parity=np.array([v.bit_count()%2 for v in range(256)],dtype=np.uint8)

    def _sector(self,sector):
        if not isinstance(sector,MultiCSSSector) or sector.code!=self.code:
            raise ValueError("sector/code mismatch")

    def _signs(self,values,mask):
        v=values&np.uint64(mask)
        v^=v>>np.uint64(32);v^=v>>np.uint64(16);v^=v>>np.uint64(8)
        return 1-2*self._parity[(v&np.uint64(255)).astype(np.intp)].astype(np.int8)

    @property
    def table_bytes(self):
        return sum(t.nbytes for ts in (self._zt,self._lt,self._gt,self._bt) for t in ts)+self._idx.nbytes+self._parity.nbytes

    def amplitudes(self,sector,indexes):
        self._sector(sector);w=_words(indexes,self.code.n)^np.uint64(sector.x)
        inside=_xor_lookup(w,self._zt)==0
        branch=_xor_lookup(w,self._lt).astype(np.intp)
        return np.where(inside,sector.sign*self._signs(w,sector.z)*sector.state[branch]*2.**(-len(self.code.sx)/2),0j)

    def from_coefficients(self,sector,branches,coefficients):
        self._sector(sector)
        b=_words(branches,self.code.k);c=_words(coefficients,len(self.code.sx))
        if b.shape!=c.shape:raise ValueError("coefficient shape")
        return _xor_lookup(b,self._bt)^_xor_lookup(c,self._gt)^np.uint64(sector.x)

    def sample_z(self,sector,count,rng):
        self._sector(sector)
        if type(count) is not int or not 1<=count<=MAX_BATCH or not isinstance(rng,np.random.Generator):
            raise ValueError("sample count or random generator")
        p=abs(sector.state)**2;p=p/p.sum()
        b=rng.choice(len(p),size=count,p=p)
        c=rng.integers(0,1<<len(self.code.sx),size=count,dtype=np.uint64)
        return self.from_coefficients(sector,b,c)

    def pauli_expectation(self,sector,x=0,z=0):
        """Hermitian Pauli i**popcount(x&z) X^x Z^z on framed state."""
        self._sector(sector);self.code.mask(x);self.code.mask(z)
        if self.code.syndrome(x,z)!=(0,0):return 0j
        a,b=self.code.logical_masks(x,z)
        val=np.vdot(sector.state[(self._idx^np.uint64(a)).astype(np.intp)],self._signs(self._idx,b)*sector.state)
        sign=-1 if parity(x,sector.z)^parity(z,sector.x) else 1
        return complex(sign*(1j**((x&z).bit_count()%4))*val)
