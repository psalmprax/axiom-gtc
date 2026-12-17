"""Large bounded matrix discovery using independently certified local tiles.

The search scales through a finite partition, not exhaustive global
structure enumeration. Dense tiles remain valid fallbacks. All admitted
coefficients are int8 and tile accumulators are int64.
"""
from dataclasses import dataclass
import numpy as np
from .structure_portfolio import Structure,discover,verify,operation_estimate
@dataclass(frozen=True)
class TiledStructure:
    shape:tuple
    tile:int
    blocks:tuple
    @property
    def bytes(self):return 24+sum(p.bytes for p in self.blocks)
    @property
    def operation_estimate(self):return sum(operation_estimate(p) for p in self.blocks)
    def apply(self,x,*,convolution='direct'):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('input contract')
        o,n=self.shape;t=self.tile;y=np.zeros((len(x),o),np.int64);k=0
        for i in range(0,o,t):
            for j in range(0,n,t):
                p=self.blocks[k];k+=1
                y[:,i:i+p.shape[0]]+=p.apply(x[:,j:j+p.shape[1]],convolution=convolution)
        return y
def verify_tiled(p,w):
    if type(p) is not TiledStructure or type(w) is not np.ndarray or w.dtype!=np.int8 or w.shape!=p.shape or p.tile not in (32,64,128):return False
    o,n=w.shape;t=p.tile
    if len(p.blocks)!=((o+t-1)//t)*((n+t-1)//t):return False
    k=0
    for i in range(0,o,t):
        for j in range(0,n,t):
            if not verify(p.blocks[k],w[i:i+t,j:j+t]):return False
            k+=1
    return True
def discover_tiled(w,*,tile=64):
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=1048576 or max(w.shape)>4096 or tile not in (32,64,128):raise ValueError('tiled discovery budget')
    o,n=w.shape;blocks=[]
    for i in range(0,o,tile):
        for j in range(0,n,tile):
            z=w[i:i+tile,j:j+tile];p=discover(z,depth=0)
            # Copy immutable payload into private read-only storage. Avoid
            # altering the independently verified coefficients after admission.
            data=tuple(np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape) if isinstance(a,np.ndarray) else a for a in p.data)
            blocks.append(Structure(p.kind,p.shape,data))
    result=TiledStructure(w.shape,tile,tuple(blocks))
    if not verify_tiled(result,w):raise ArithmeticError('independent tile verification')
    return result
