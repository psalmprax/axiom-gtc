"""Measured bounded global execution portfolio with independent exact oracle."""
from dataclasses import dataclass
import statistics,time
import numpy as np
from .global_structure import (_domain,_immutable,discover_global_rank,discover_global_convolution,discover_global_kronecker,discover_global_dictionary,discover_scaled_dictionary,discover_tiled)
@dataclass(frozen=True)
class DenseRoute:
    weight:np.ndarray
    @property
    def bytes(self):return self.weight.nbytes
    def apply(self,x):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.weight.shape[1] or not 1<=len(x)<=256:raise ValueError('dense route input')
        return x.astype(np.int64)@self.weight.astype(np.int64).T
@dataclass(frozen=True)
class GlobalSelection:
    name:str
    plan:object
    calibration_ns:tuple
    holdout_ns:int
    dense_holdout_ns:int
    @property
    def bytes(self):return self.plan.bytes
    def apply(self,x):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or not 1<=len(x)<=256:raise ValueError('selection input')
        return self.plan.apply(x)

def select_global(w,calibration,holdout,*,max_bytes=None,rounds=3,include_tiles=False):
    if not _domain(w) or type(rounds) is not int or not 2<=rounds<=9 or type(include_tiles) is not bool:raise ValueError('selection domain')
    for x in (calibration,holdout):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=w.shape[1] or not 1<=len(x)<=32:raise ValueError('selection sample')
    # Distinct array objects alone are insufficient; reject overlapping
    # activation rows, including reordered/subset duplicates.
    if set(row.tobytes() for row in calibration)&set(row.tobytes() for row in holdout):raise ValueError('independent holdout rows required')
    if max_bytes is None:max_bytes=w.nbytes
    if type(max_bytes) is not int or max_bytes<1:raise ValueError('storage cap')
    dense=DenseRoute(_immutable(w))
    routes=[('dense',dense)]
    for name,fn in (('rank',discover_global_rank),('convolution',discover_global_convolution),('kronecker',discover_global_kronecker),('dictionary',discover_global_dictionary),('scaled_dictionary',discover_scaled_dictionary)):
        p=fn(w)
        if p is not None:routes.append((name,p))
    if include_tiles:routes.append(('tiled',discover_tiled(w)))
    def timing(p,x):
        values=[]
        for _ in range(rounds):
            t=time.perf_counter_ns();p.apply(x);values.append(time.perf_counter_ns()-t)
        return int(statistics.median(values))
    ref=dense.apply(calibration);scores=[]
    for name,p in routes:
        if p.bytes>max_bytes:continue
        if not np.array_equal(p.apply(calibration),ref):raise ArithmeticError('calibration execution mismatch')
        scores.append((timing(p,calibration),name,p))
    if not scores:raise ValueError('no candidate meets storage cap')
    _,name,p=min(scores,key=lambda a:(a[0],a[1]))
    # Holdout verifies and measures only the selected route; never reselect.
    if not np.array_equal(p.apply(holdout),dense.apply(holdout)):raise ArithmeticError('holdout execution mismatch')
    return GlobalSelection(name,p,tuple((n,t) for t,n,_ in scores),timing(p,holdout),timing(dense,holdout))
