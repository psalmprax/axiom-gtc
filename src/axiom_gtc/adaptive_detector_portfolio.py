"""Opt-in bounded QEC decoder using actually measured split/joint histories.

Two R18 portfolio candidates and a conditionally reweighted split candidate
are evaluated first. Consensus can accept early; otherwise compute remaining
R18 candidates. The accurate option adds parity-preserving local moves and
a cross-basis marginal likelihood score fixed before held-out validation.
Neither policy is a universally exact decoder; probabilities are surrogate
marginals. Existing R18 runtime and frozen benchmark remain unchanged.
"""
from collections import defaultdict,Counter
import math
import numpy as np
from .correlated_detector_qec import detector_view,categorical_columns
from .information_css_schedule import event_signatures
from .parity_path_refiner import ParityPathRefiner
from .conditional_parity_likelihood import ExtraParityLikelihood

def _matrix(cols,width):
    from scipy.sparse import csc_matrix
    keys=sorted(k for k in cols if k[0] and cols[k]>0)
    indices=[];ptr=[0]
    for d,_ in keys:
        while d:
            q=d&-d;indices.append(q.bit_length()-1);d^=q
        ptr.append(len(indices))
    return keys,csc_matrix((np.ones(len(indices),np.uint8),np.array(indices,np.int32),np.array(ptr,np.int32)),shape=(width,len(keys))),np.asarray([cols[k] for k in keys])

def _choose(paths,score,logical):
    if not paths:raise ValueError("empty candidate set")
    vals=[(score(p),logical(p)) for p in paths];mn=min(v[0] for v in vals);m=defaultdict(float)
    for c,l in vals:m[l]+=math.exp(mn-c)
    return max(m,key=lambda k:(m[k],-k))

class AdaptiveDetectorPortfolio:
    def __init__(self,s,response,axis,rounds,profile,*,policy="accurate",events=None):
        from .ldpc_compat import make_decoder
        if policy not in ("accurate","fast"):raise ValueError("policy")
        if set(profile)!={"cnot","prep","idle","readout","correlated_idle"} or not any(profile.values()) or any(not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<.5 for p in profile.values()):raise ValueError("noise profile")
        self.policy=policy;self.stats=Counter()
        self.view=detector_view(s,response,axis,rounds,joint=False);self.joint=detector_view(s,response,axis,rounds,joint=True)
        es=event_signatures(s) if events is None else events
        _,cols=categorical_columns(s,self.view,profile,es)
        self.keys,self.H,self.pr=_matrix(cols,self.view.width);self.cost=np.log((1-self.pr)/self.pr)
        self.R=ParityPathRefiner(self.keys,self.cost,replacement_cap=4,cache_size=8192)
        self.extra=ExtraParityLikelihood(s,self.view,self.joint,profile,es,self.keys)
        configs=[("minimum_sum",1.,"serial",40,5),("minimum_sum",.625,"parallel",50,2),("product_sum",1.,"serial",50,2),("minimum_sum",.8,"serial",60,2)]
        self.decoders=[make_decoder(self.H,error_channel=self.pr.tolist(),max_iter=it,bp_method=bp,ms_scaling_factor=scale,schedule=schedule,osd_order=order) for bp,scale,schedule,it,order in configs]
        self.extra_decoder=make_decoder(self.H,error_channel=self.pr.tolist(),max_iter=36,bp_method="minimum_sum",ms_scaling_factor=.8,schedule="parallel",osd_order=2)
        # Exact projection map from the actually observed joint history.
        self.split_columns=tuple(t*self.joint.obs_width+i for t in range(rounds) for i in self.view.history_positions)+tuple(range(rounds*self.joint.obs_width,self.joint.width))
    def _path(self,dec,sy):
        v=np.asarray(dec.decode(sy),dtype=np.uint8)
        return tuple(map(int,np.flatnonzero(v))) if np.array_equal((self.H@v)&1,sy) else None
    def decode(self,d,jd):
        from .streamed_information_qec import project
        if type(d) is not int or type(jd) is not int or not 0<=d<1<<self.view.width or not 0<=jd<1<<self.joint.width or project(jd,self.split_columns)!=d:
            raise ValueError("inconsistent observed detector history")
        R=self.R;self.stats["shots"]+=1
        if not d:self.stats["zero"]+=1;return 0,True,0
        sy=np.fromiter((d>>q&1 for q in range(self.view.width)),dtype=np.uint8,count=self.view.width)
        first=[self._path(dec,sy) for dec in self.decoders[:2]]
        from .ldpc_compat import bp_converged
        conv=[bp_converged(dec) for dec in self.decoders[:2]]
        firstset=tuple(set(p for p in first if p is not None))
        samepath=first[0] is not None and first[0]==first[1]
        samelog=all(p is not None for p in first) and R.logical(first[0])==R.logical(first[1])
        obs=self.extra.observed(jd);wcost=self.extra.reweighted_cost(self.cost,obs,.25)
        self.extra_decoder.update_channel_probs(1/(1+np.exp(np.clip(wcost,.25,700.))))
        ep=self._path(self.extra_decoder,sy)
        if samelog and (any(conv) or samepath) and ep is not None and R.logical(ep)==R.logical(first[0]):
            self.stats["early_consensus"]+=1
            return R.logical(first[0]),True,len(firstset)
        self.stats["fallback"]+=1
        raw=first+[self._path(dec,sy) for dec in self.decoders[2:]]
        paths=tuple(set(p for p in raw if p is not None))
        candidate=set(paths)|({ep} if ep is not None else set())
        if not candidate:self.stats["refused"]+=1;return 0,False,0
        if self.policy=="fast":return _choose(candidate,R.score,R.logical),True,len(candidate)
        refined=R.refine(sorted(paths,key=lambda p:(R.score(p),p))[:2],d,beam=4,iterations=1,slack=2.) if paths else {"paths":(),"checks":0}
        self.stats["local_move_checks"]+=refined["checks"]
        pool=set(candidate)|set(refined["paths"]);nll={p:self.extra.nll(p,obs) for p in pool}
        if any(R.syndrome(p)!=d for p in pool):raise ArithmeticError("candidate path invalid")
        return _choose(pool,lambda p:R.score(p)+.25*nll[p],R.logical),True,len(pool)
