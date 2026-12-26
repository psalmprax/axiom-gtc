"""Opt-in real state storage and specialized RY/CNOT of a batched CSS sector.

Real states and real gates are preserved in float64. Any genuinely complex
generic unitary promotes the state to complex128 through the ordinary
reference path. No imaginary component is ever rounded away.
"""
import numpy as np
from .batched_css_sector import BatchedCSSSector

class RealBatchedCSSSector(BatchedCSSSector):
    def __init__(self,code,rows,active=(),state=None,*,fixed=None):
        super().__init__(code,rows,active,state,fixed=fixed)
        if not np.any(self.state.imag):self.state=self.state.real.copy()
        self._cnot_plans={}

    @property
    def preserves_real(self):
        return self.state.dtype==np.dtype(np.float64)

    def ry(self,angle,site):
        if type(site) is not int or site not in self.active:raise ValueError("inactive RY site")
        raw=np.asarray(angle)
        if raw.dtype.kind not in "iuf":raise ValueError("real RY angle required")
        a=np.asarray(raw,dtype=np.float64)
        if a.shape not in ((),(self.rows,)) or not np.isfinite(a).all():raise ValueError("RY angle domain")
        self.canonicalize()
        h=1<<self.active.index(site)
        view=self.state.reshape(self.rows,-1,2,h)
        x=view[:,:,0,:].copy();y=view[:,:,1,:].copy()
        c=np.cos(a/2);s=np.sin(a/2)
        if a.ndim:c=c[:,None,None];s=s[:,None,None]
        view[:,:,0,:]=c*x-s*y;view[:,:,1,:]=s*x+c*y
        return self

    def cnot(self,control,target):
        if type(control) is not int or type(target) is not int or control==target or control not in self.active or target not in self.active:raise ValueError("inactive/invalid CNOT sites")
        self.canonicalize();key=(control,target)
        p=self._cnot_plans.get(key)
        if p is None:
            idx=np.arange(self.state.shape[1],dtype=np.int32)
            p=idx^(((idx>>self.active.index(control))&1)<<self.active.index(target))
            if len(self._cnot_plans)>=8:self._cnot_plans.pop(next(iter(self._cnot_plans)))
            self._cnot_plans[key]=p
        self.state=self.state[:,p].copy()
        return self

    def logical(self,u,sites):
        # Generic complex gates retain full reference semantics. Real gates
        # can retain real storage, but use the reference unitary validation.
        u=np.asarray(u,dtype=complex)
        real=self.preserves_real and not np.any(u.imag)
        super().logical(u,sites)
        if real:
            if np.any(self.state.imag):raise RuntimeError("real gate produced imaginary result")
            self.state=self.state.real.copy()
        return self
