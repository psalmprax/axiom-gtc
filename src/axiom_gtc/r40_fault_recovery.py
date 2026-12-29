"""Observed-only target-syndrome path search with conditional likelihood.

The projected conditional probability model is approximate, but every
candidate and exchange preserves exact target detector parity. Path costs
are evaluated using model probabilities, never logical ground truth.
"""
from collections import defaultdict
from itertools import combinations
import math
import numpy as np
from .r39_joint_recovery import ConditionalRecovery

def _mask(items):
    return sum(1<<int(i) for i in items)

class ExactExchange:
    """Bounded local path search; exact pair signature complement lookup."""
    def __init__(self,cols):
        self.cols=tuple(cols);by=defaultdict(list);incident=defaultdict(list)
        for i,(d,l,p) in enumerate(cols):
            if d<=0:raise ValueError("zero detector column")
            by[d].append(i)
            while d:
                b=d&-d;incident[b.bit_length()-1].append(i);d^=b
        self.by={k:tuple(v) for k,v in by.items()}
        self.incident={k:tuple(v) for k,v in incident.items()}
        self._replacement_cache={}
    def signature(self,path):
        d=l=0
        for i in path:d^=self.cols[i][0];l^=self.cols[i][1]
        return d,l
    def replacements(self,s):
        if s in self._replacement_cache:return self._replacement_cache[s]
        result=tuple(self._uncached_replacements(s))
        if len(self._replacement_cache)>=16384:self._replacement_cache.clear()
        self._replacement_cache[s]=result
        return result
    def _uncached_replacements(self,s):
        if not s:
            yield ();return
        for i in self.by.get(s,()):yield (i,)
        # Exactly one member of a pair producing nonzero s contains
        # any fixed bit of s. Choose the rarest such detector.
        bits=[];v=s
        while v:
            b=v&-v;bits.append(b.bit_length()-1);v^=b
        pivot=min(bits,key=lambda q:(len(self.incident.get(q,())),q))
        for i in self.incident.get(pivot,()):
            for j in self.by.get(s^self.cols[i][0],()):
                if i!=j:yield (i,j)
    def optimize(self,path,cost,max_steps=2,max_focus=16):
        cur=set(path);s,_=self.signature(cur);cost=tuple(map(float,cost))
        for _ in range(max_steps):
            best_delta=0.;best=None
            focus=sorted(cur,key=lambda i:(-cost[i],i))[:max_focus]
            for remove in [*((i,) for i in focus),*combinations(focus,2)]:
                d=0
                for i in remove:d^=self.cols[i][0]
                rem=set(remove);retained=cur-rem;base=-sum(cost[i] for i in remove)
                for add in self.replacements(d):
                    delta=base+sum(-cost[j] if j in retained else cost[j] for j in add)
                    if delta<best_delta-1e-12:
                        # Repeated index excluded by replacement generator.
                        nxt=retained.symmetric_difference(add)
                        best_delta=delta;best=nxt
            if best is None:break
            if self.signature(best)[0]!=s:raise ArithmeticError("exchange changed target syndrome")
            cur=best
        return tuple(sorted(cur))
    def choose(self,paths,cost,syndrome):
        choices={};seen=set();cost=tuple(map(float,cost))
        for path in paths:
            p=tuple(sorted(set(path)))
            if p in seen:continue
            seen.add(p)
            if self.signature(p)[0]!=syndrome:continue
            for q in (p,self.optimize(p,cost)):
                d,l=self.signature(q)
                if d!=syndrome:raise ArithmeticError("target syndrome")
                choices[q]=(float(sum(cost[i] for i in q)),l)
        if not choices:return None
        p=min(choices,key=lambda p:(choices[p][0],p))
        return choices[p][1],len(choices)

class FaultAwareRecovery(ConditionalRecovery):
    """Reuse R39 conditional inference, add exact likelihood path comparison."""
    def __init__(self,joint_dem,split_dem,split_columns):
        super().__init__(joint_dem,split_columns)
        import tesseract_decoder as td
        self.exchange_engine=ExactExchange(self.cols)
        self.unconditional=self._aggregate(1/(1+np.exp(self.prior)))[self.use]
        self.key_to_index={(d,l):i for i,(d,l,p) in enumerate(self.cols)}
        cfg=td.tesseract.TesseractConfig(dem=split_dem,det_orders=[list(range(split_dem.num_detectors))],
            det_beam=10,beam_climbing=True,no_revisit_dets=True,merge_errors=True,
            pqlimit=5000,sparsify_errors=True,sparsify_base_degree=3,sparsify_reactivate_limit=-1)
        self.external=td.tesseract.TesseractDecoder(cfg)
        self.external_keys=[(_mask(e.symptom.detectors),_mask(e.symptom.observables)) for e in self.external.errors]
    def split_path(self,target):
        errors=self.external.decode_to_errors(np.asarray(target,dtype=bool))
        prediction=_mask(i for i,v in enumerate(self.external.get_observables_from_errors(errors)) if v)
        path=set()
        for i in errors:
            key=self.external_keys[i]
            if key not in self.key_to_index:return prediction,None
            j=self.key_to_index[key]
            if j in path:path.remove(j)
            else:path.add(j)
        return prediction,tuple(sorted(path))
    def decode_all(self,syndrome,*,primary_only=False):
        sy=np.asarray(syndrome,dtype=np.uint8)
        if sy.shape!=(self.joint_n,) or np.any(sy>1):raise ValueError("joint syndrome")
        target=sy[list(self.target)];s=int.from_bytes(np.packbits(target,bitorder="little").tobytes(),"little")
        cond=self.conditional_marginals(sy[list(self.opposite)])
        pp=cond[self.use]
        shift=set(int(i) for i in np.flatnonzero(pp>.5));d,l=self.exchange_engine.signature(shift)
        zero_shift=0
        for j in self.zeros:
            if cond[j]>.5:zero_shift^=self.keys[j][1]
        residual=s^d
        if residual:
            p=np.clip(np.minimum(pp,1-pp),1e-8,.499999)
            self.decoder.update_channel_probs(p)
            arr=np.fromiter((residual>>j&1 for j in range(self.n)),dtype=np.uint8,count=self.n)
            fix=self._complete(arr,residual,self.decoder)
            path=None if fix is None else tuple(sorted(shift.symmetric_difference(fix)))
        else:path=tuple(sorted(shift))
        if path is not None and self.exchange_engine.signature(path)[0]!=s:raise ArithmeticError("conditional path")
        split,extpath=self.split_path(target)
        if extpath is not None:
            ds,ls=self.exchange_engine.signature(extpath)
            if ds!=s or ls!=split:extpath=None
        old=split if path is None else self.exchange_engine.signature(path)[1]^zero_shift
        paths=[p for p in (path,extpath) if p is not None]
        dyn=np.log((1-np.clip(pp,1e-8,1-1e-8))/np.clip(pp,1e-8,1-1e-8))
        prior=np.log((1-np.clip(self.unconditional,1e-8,1-1e-8))/np.clip(self.unconditional,1e-8,1-1e-8))
        vals={}
        modes=(("r40-conditional-path",dyn),) if primary_only else (("r40-conditional-path",dyn),("r40-tempered-path",.5*(dyn+prior)))
        for name,cost in modes:
            chosen=self.exchange_engine.choose(paths,cost,s)
            vals[name]=old if chosen is None else chosen[0]^zero_shift
        return {"split":split,"r39-conditional":old,**vals},{"r39_valid":path is not None,"split_path_valid":extpath is not None}
