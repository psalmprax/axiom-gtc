"""Approximate cross-basis conditional parity likelihood for candidate paths.

The additional detector bits are physically observed in the joint memory
record. Per-column marginals derived from physical fault alternatives are
 combined as XOR marginals. Correlations among bits and between candidate
columns are not exact posterior inference; the score is opt-in and must be
validated on separate data.
"""
from collections import defaultdict
import numpy as np
from .information_css_schedule import domain_size
from .streamed_information_qec import project

class ExtraParityLikelihood:
    def __init__(self,s,split,joint,p,events,keys):
        if split.joint or not joint.joint or split.axis!=joint.axis or split.rounds!=joint.rounds:raise ValueError("detector view")
        # Both views have the same final boundary; only extraction history differs.
        pos=[t*joint.obs_width+i for t in range(joint.rounds)
             for i in range(joint.obs_width) if i not in split.history_positions]
        self.extra_positions=tuple(pos);width=len(pos);self.keys=tuple(keys)
        if len(keys)*max(1,width)>8_000_000:raise ValueError("conditional likelihood resource cap")
        lookup={k:i for i,k in enumerate(keys)};mass=np.zeros(len(keys));bitmass=np.zeros((len(keys),width));basegroups=defaultdict(lambda:np.zeros(width))
        def bits(v):
            while v:
                b=v&-v;yield b.bit_length()-1;v^=b
        for e in events:
            if not p[e.kind]:continue
            w=p[e.kind]/domain_size(e.kind)
            for t in range(split.rounds):
                ds,ls=split.error_column(e.history,e.joint,t);dj,lj=joint.error_column(e.history,e.joint,t)
                if ls!=lj:raise ArithmeticError("logical view mismatch")
                extra=project(dj,self.extra_positions)
                if ds:
                    idx=lookup.get((ds,ls))
                    if idx is None:continue
                    mass[idx]+=w
                    for j in bits(extra):bitmass[idx,j]+=w
                else:
                    g=basegroups[t,e.location,e.kind]
                    for j in bits(extra):g[j]+=w
        # Terminal data readouts have zero extra bits, but their conditional
        # split mass is included so the corresponding likelihood is not biased.
        for q in range(s.n):
            ds,ls=split.readout_column(q);idx=lookup.get((ds,ls))
            if idx is not None:mass[idx]+=p["readout"]
        self.conditional=np.divide(bitmass,mass[:,None],out=np.zeros_like(bitmass),where=mass[:,None]>0)
        base=np.ones(width)
        for val in basegroups.values():base*=1-2*val
        self.base_parity=base;self.factors=1-2*self.conditional
        if not np.isfinite(self.factors).all() or np.any(abs(self.factors)>1+1e-10):raise ArithmeticError("conditional probability")
        np.clip(self.factors,-1.,1.,out=self.factors)
    def observed(self,joint_mask):
        v=project(joint_mask,self.extra_positions)
        return np.fromiter((bool(v>>j&1) for j in range(len(self.extra_positions))),dtype=bool,count=len(self.extra_positions))
    def nll(self,path,observed):
        parity=self.base_parity.copy()
        if path:parity*=np.prod(self.factors[list(path)],axis=0)
        p=np.clip((1-parity)/2,1e-5,1-1e-5)
        return float(-np.log(np.where(observed,p,1-p)).sum())

    def reweighted_cost(self,cost,observed,strength=.25):
        """Bounded marginal log-likelihood adjustment: purely heuristic."""
        if not 0<=strength<=2:raise ValueError("weight")
        cost=np.asarray(cost,dtype=float)
        if len(cost)!=len(self.keys) or not np.isfinite(cost).all():raise ValueError("cost")
        base=np.clip((1-self.base_parity)/2,1e-5,1-1e-5)
        q=np.clip((1-self.factors*self.base_parity[None,:])/2,1e-5,1-1e-5)
        logratio=np.log(np.where(observed[None,:],q,1-q))-np.log(np.where(observed,base,1-base))[None,:]
        return np.maximum(.25,cost-strength*logratio.sum(axis=1))
