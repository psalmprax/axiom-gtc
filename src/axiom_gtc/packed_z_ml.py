"""Exact biased independent-Z truncated ML decoder for multi-CSS geometry.

Weights through radius four are aggregated by measured syndrome and complete
logical character, then the most probable character is selected. Omitted
weight >=5 mass is not assumed to be corrected. Packed lookup retains only
one representative per observed syndrome.
"""
from itertools import combinations
import math
import numpy as np
from .multi_css_sector import MultiCSSCode,MultiCSSSector

_MISSING=np.uint64((1<<64)-1)

class PackedZML:
    def __init__(self,code):
        if not isinstance(code,MultiCSSCode) or code.n!=64 or not 1<=len(code.sx)<=20:
            raise ValueError("64-data code and bounded X-check width required")
        self.code=code;k=code.k
        columns=np.array([sum(((x>>q)&1)<<i for i,x in enumerate(code.lx+code.sx)) for q in range(64)],np.uint64)
        keys=[];masks=[];weights=[]
        for w in range(5):
            n=math.comb(64,w)
            a=np.fromiter((i for pos in combinations(range(64),w) for i in pos),dtype=np.int16,count=n*w).reshape(n,w)
            v=np.zeros(n,np.uint64);m=v.copy()
            for j in range(w):
                q=a[:,j];v^=columns[q];m|=np.uint64(1)<<q.astype(np.uint64)
            keys.append(v);masks.append(m);weights.append(np.full(n,9999**(4-w),np.uint64))
        keys=np.concatenate(keys);masks=np.concatenate(masks);weights=np.concatenate(weights)
        order=np.argsort(keys,kind="stable");keys=keys[order];masks=masks[order];weights=weights[order]
        at=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
        masses=np.add.reduceat(weights,at)
        syn=keys[at]>>np.uint64(k)
        group=np.r_[0,np.flatnonzero(syn[1:]!=syn[:-1])+1]
        maxima=np.maximum.reduceat(masses,group)
        # Each logical class is already grouped. Break ties deterministically
        # by lowest logical character, choose first representative in that key.
        repeats=np.diff(np.r_[group,len(masses)])
        indexes=np.arange(len(masses),dtype=np.int64)
        eligible=np.where(masses==np.repeat(maxima,repeats),indexes,len(masses))
        winner=np.minimum.reduceat(eligible,group)
        table=np.full(1<<len(code.sx),_MISSING,dtype=np.uint64)
        table[syn[group].astype(np.intp)]=masks[at[winner]]
        table.flags.writeable=False
        self._table=table
        self.patterns=len(keys);self.syndromes=len(group);self.logical_classes=len(at)
        self.failure_units=int(weights.sum())-int(maxima.sum())

    @property
    def retained_table_bytes(self):return self._table.nbytes

    def representative(self,syn):
        if type(syn) is not int or not 0<=syn<len(self._table):
            raise ValueError("Z syndrome range")
        result=self._table[syn]
        return None if result==_MISSING else int(result)


class ParityPhysicalMLDecoder:
    """Combine physical-minweight X (certified short-list) with Z ML <=4.

    X decoder must expose code, decode_x(syndrome), and the certified physical
    minimum-weight extension route; it is not the effective-only BCH decoder.
    """
    def __init__(self,x_decoder,z_decoder):
        from .bch_css_decoder import BCHMultiCSSDecoder
        if not isinstance(x_decoder,BCHMultiCSSDecoder) or not getattr(x_decoder,"physical_min_weight",False) or not isinstance(z_decoder,PackedZML) or x_decoder.code!=z_decoder.code:
            raise ValueError("physical-minweight BCH and matched Z code required")
        self.code=x_decoder.code;self.x_decoder=x_decoder;self.z_decoder=z_decoder

    def representative(self,syn):
        if type(syn) is not tuple or len(syn)!=2:raise ValueError("syndrome pair")
        x=self.x_decoder.decode_x(syn[0]);z=self.z_decoder.representative(syn[1])
        return None if x is None or z is None else (x,z)

    def correct(self,sector):
        if not isinstance(sector,MultiCSSSector) or sector.code!=self.code:raise ValueError("sector/code mismatch")
        syn=sector.syndrome();rep=self.representative(syn)
        if rep is None:return None
        sector.pauli(*rep).canonicalize()
        return syn
