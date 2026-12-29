"""Observed-only joint detector recovery, with exact path parity validation.

Physical sampling remains Stim. Decoder candidates use the independent
binary DEM representation (for disjoint correlated-idle channels this is
an explicitly approximate decoder model). The candidate path cost is
sum(log((1-p)/p)). Local syndrome-preserving exchanges are exact on the
chosen DEM. A finite path portfolio is not an exact posterior.
"""
from collections import defaultdict
import math
import numpy as np
from scipy.sparse import csc_matrix

def _masks(targets):
    d=l=0
    for t in targets:
        if t.is_relative_detector_id():d^=1<<t.val
        elif t.is_logical_observable_id():l^=1<<t.val
        elif not t.is_separator():raise ValueError("unexpected DEM target")
    return d,l

def model_columns(dem):
    cols=[]
    for ins in dem.flattened():
        if ins.type!="error":continue
        p=float(ins.args_copy()[0]);d,l=_masks(ins.targets_copy())
        if not math.isfinite(p) or not 0<p<.5:raise ValueError("unsupported DEM probability")
        if d:cols.append((d,l,p))
    if not cols:raise ValueError("empty nonzero-syndrome model")
    return tuple(cols)

class PathGeometry:
    """Exact syndrome arithmetic and greedy one/two-to-one exchanges."""
    def __init__(self,cols):
        self.cols=tuple(cols)
        if any(not isinstance(d,int) or not isinstance(l,int) or d<=0 or l<0 or not 0<p<.5 for d,l,p in cols):raise ValueError("column")
        self.cost=tuple(math.log((1-p)/p) for _,_,p in cols)
        by=defaultdict(list)
        for i,(d,l,p) in enumerate(cols):by[d].append(i)
        self.by={k:tuple(sorted(v,key=lambda i:(self.cost[i],i))) for k,v in by.items()}
    def path(self,bits):
        b=tuple(sorted(map(int,bits)))
        if len(set(b))!=len(b) or any(not 0<=i<len(self.cols) for i in b):raise ValueError("path")
        d=l=0
        for i in b:d^=self.cols[i][0];l^=self.cols[i][1]
        return d,l,sum(self.cost[i] for i in b)
    def exchange(self,bits,*,max_steps=8):
        bits=tuple(sorted(bits));d,_,cost=self.path(bits);cur=set(bits)
        from itertools import combinations
        for _ in range(max_steps):
            best=None
            for remove in [*( (i,) for i in sorted(cur)),*combinations(sorted(cur),2)]:
                sig=0
                for i in remove:sig^=self.cols[i][0]
                # Cancel identical-signature pairs or use cheapest replacement.
                if sig==0:alternatives=[None]
                else:alternatives=self.by.get(sig,())[:2]
                for j in alternatives:
                    nxt=cur-set(remove)
                    if j is not None:nxt.symmetric_difference_update((j,))
                    key=tuple(sorted(nxt));dd,_,cc=self.path(key)
                    if dd!=d:raise ArithmeticError("exchange syndrome changed")
                    if cc<cost-1e-12 and (best is None or (cc,key)<best):best=(cc,key)
            if best is None:break
            cost,key=best;cur=set(key)
        return tuple(sorted(cur))
    def select(self,paths,syndrome,*,exchange=True):
        candidates={}
        for bits in paths:
            raw=tuple(sorted(bits));d,l,c=self.path(raw)
            if d!=syndrome:continue
            candidates[raw]=(l,c)
            if exchange:
                opt=self.exchange(raw);d,l,c=self.path(opt)
                if d!=syndrome:raise ArithmeticError("exchange invalid")
                candidates[opt]=(l,c)
        if not candidates:return None
        best=min(c for l,c in candidates.values())
        mass=defaultdict(float)
        # Unique physical DEM paths only; approximate truncated logical mass.
        for l,c in candidates.values():mass[l]+=math.exp(best-c)
        logical=max(mass,key=lambda l:(mass[l],-l))
        return logical,len(candidates)

class JointRecovery:
    """One or two BP/packed syndrome-completion proposals followed by exact syndrome exchanges.

    Each candidate is checked against every actually observed detector,
    not merely target-axis detectors. Fallback to the external split
    prediction is used only when no valid full-history candidate exists.
    """
    def __init__(self,dem):
        from ldpc import BpDecoder
        self.n=dem.num_detectors;self.k=dem.num_observables
        self.cols=model_columns(dem);self.geometry=PathGeometry(self.cols)
        indices=[];ptr=[0]
        for d,_,_ in self.cols:
            while d:
                q=d&-d;indices.append(q.bit_length()-1);d^=q
            ptr.append(len(indices))
        self.H=csc_matrix((np.ones(len(indices),np.uint8),np.array(indices,np.int32),np.array(ptr,np.int32)),
                          shape=(self.n,len(self.cols)))
        probs=[p for _,_,p in self.cols]
        # Exact syndrome completion is implemented directly with Python's
        # packed GF(2) integers. Avoid dense OSD matrices across 10k columns.
        self.rank=self._rank()
        self.decoders=[
            BpDecoder(self.H,error_channel=probs,max_iter=20,bp_method="minimum_sum",ms_scaling_factor=.8,
                      schedule="serial",input_vector_type="syndrome",omp_thread_count=1),
            BpDecoder(self.H,error_channel=probs,max_iter=25,bp_method="product_sum",
                      schedule="parallel",input_vector_type="syndrome",omp_thread_count=1)]
    def _rank(self):
        basis={}
        for d,_,_ in self.cols:
            while d:
                p=d.bit_length()-1
                if p not in basis:basis[p]=d;break
                d^=basis[p]
        return len(basis)
    def _complete(self,sy,s,bp):
        v=np.asarray(bp.decode(sy),dtype=np.uint8)
        if v.shape!=(len(self.cols),) or np.any(v>1):return None
        bits=set(int(j) for j in np.flatnonzero(v));d,_,_=self.geometry.path(bits)
        if d==s:return tuple(sorted(bits))
        llr=np.asarray(bp.log_prob_ratios,dtype=float)
        if llr.shape!=(len(self.cols),) or not np.isfinite(llr).all():return None
        bits=set(int(j) for j in np.flatnonzero(llr<0));d,_,_=self.geometry.path(bits)
        residual=s^d
        if not residual:return tuple(sorted(bits))
        # Least-reliable-first independent columns, order-zero syndrome
        # completion. Witnesses are sparse Python sets, never dense vectors.
        basis={}
        for j in np.argsort(np.abs(llr),kind="stable"):
            j=int(j);d=self.cols[j][0];w=1<<j
            while d:
                p=d.bit_length()-1
                if p not in basis:basis[p]=(d,w);break
                z,k=basis[p];d^=z;w^=k
            if len(basis)==self.rank:break
        fix=0
        while residual:
            p=residual.bit_length()-1
            if p not in basis:return None
            d,w=basis[p];residual^=d;fix^=w
        while fix:
            b=fix&-fix;j=b.bit_length()-1;fix^=b
            if j in bits:bits.remove(j)
            else:bits.add(j)
        out=tuple(sorted(bits))
        if self.geometry.path(out)[0]!=s:raise ArithmeticError("completion syndrome")
        return out
    def decode(self,syndrome,fallback):
        sy=np.asarray(syndrome,dtype=np.uint8)
        if sy.shape!=(self.n,) or np.any(sy>1):raise ValueError("syndrome")
        s=int.from_bytes(np.packbits(sy,bitorder="little").tobytes(),"little")
        if s==0:return (0,0,{"valid":2,"paths":1})
        paths=[];single=None
        for i,dec in enumerate(self.decoders):
            bits=self._complete(sy,s,dec)
            if bits is None:continue
            d,l,_=self.geometry.path(bits)
            if d!=s:raise ArithmeticError("independent parity mismatch")
            paths.append(bits)
            if i==0:single=l
        result=self.geometry.select(paths,s,exchange=True)
        return fallback if single is None else single, fallback if result is None else result[0],{"valid":len(paths),"paths":0 if result is None else result[1]}

class ConditionalRecovery(JointRecovery):
    """Fast opposite-axis BP marginal conditioning and target parity completion.

    This is deliberately not a full-joint path certificate: independent
    XOR aggregation of conditioned marginals discards correlations created
    by the opposite measurements. All target path syndromes remain exact.
    """
    def __init__(self,joint_dem,split_columns,iterations=3):
        from ldpc import BpDecoder
        self.joint_n=joint_dem.num_detectors;self.k=joint_dem.num_observables
        self.target=tuple(split_columns)
        if len(set(self.target))!=len(self.target) or any(not 0<=i<self.joint_n for i in self.target):
            raise ValueError("split projection")
        self.opposite=tuple(i for i in range(self.joint_n) if i not in set(self.target))
        self.n=len(self.target);self.iters=iterations
        if not self.opposite or not 1<=iterations<=8:raise ValueError("opposite detectors/iterations")
        tmap={q:i for i,q in enumerate(self.target)};omap={q:i for i,q in enumerate(self.opposite)}
        joint=model_columns(joint_dem);ev=[];ec=[];prior=[];keys=[];membership=[]
        by={}
        for i,(d,l,p) in enumerate(joint):
            prior.append(math.log((1-p)/p));td=0
            while d:
                b=d&-d;q=b.bit_length()-1;d^=b
                if q in tmap:td^=1<<tmap[q]
                else:ev.append(i);ec.append(omap[q])
            if td or l:
                key=(td,l)
                if key not in by:by[key]=len(keys);keys.append(key)
                membership.append((i,by[key]))
        self.prior=np.asarray(prior)
        self.ev=np.asarray(ev,dtype=np.int32);self.ec=np.asarray(ec,dtype=np.int32)
        self.group_vars=np.array([i for i,j in membership],dtype=np.int32)
        self.group_ids=np.array([j for i,j in membership],dtype=np.int32)
        self.keys=tuple(keys)
        self.use=np.array([i for i,(d,l) in enumerate(keys) if d],dtype=np.int32)
        self.zeros=np.array([i for i,(d,l) in enumerate(keys) if not d],dtype=np.int32)
        probs=self._aggregate(1/(1+np.exp(self.prior)))
        self.cols=tuple((keys[i][0],keys[i][1],max(1e-8,min(.499999,probs[i]))) for i in self.use)
        self.geometry=PathGeometry(self.cols);self.rank=self._rank()
        indices=[];ptr=[0]
        for d,_,_ in self.cols:
            while d:
                q=d&-d;indices.append(q.bit_length()-1);d^=q
            ptr.append(len(indices))
        self.H=csc_matrix((np.ones(len(indices),np.uint8),np.array(indices,np.int32),np.array(ptr,np.int32)),
            shape=(self.n,len(self.cols)))
        self.decoder=BpDecoder(self.H,error_channel=[p for _,_,p in self.cols],max_iter=20,
            bp_method="minimum_sum",ms_scaling_factor=.8,schedule="serial",input_vector_type="syndrome",omp_thread_count=1)
    def _aggregate(self,prob):
        v=1-2*prob[self.group_vars]
        log=np.bincount(self.group_ids,weights=np.log(np.maximum(np.abs(v),1e-15)),minlength=len(self.keys))
        sign=1-2*(np.bincount(self.group_ids,weights=(v<0),minlength=len(self.keys)).astype(np.int32)%2)
        return (1-sign*np.exp(log))*.5
    def conditional_marginals(self,opp):
        opp=np.asarray(opp,dtype=np.uint8)
        if opp.shape!=(len(self.opposite),) or np.any(opp>1):raise ValueError("opposite syndrome")
        q=self.prior[self.ev].copy();tot=np.zeros(len(self.prior))
        for _ in range(self.iters):
            t=np.tanh(np.clip(q,-30,30)/2)
            log=np.log(np.maximum(np.abs(t),1e-15));neg=(t<0).astype(np.int32)
            sums=np.bincount(self.ec,weights=log,minlength=len(opp))
            signs=np.bincount(self.ec,weights=neg,minlength=len(opp)).astype(np.int32)+opp.astype(np.int32)
            val=(1-2*((signs[self.ec]-neg)%2))*np.exp(np.minimum(0,sums[self.ec]-log))
            ext=2*np.arctanh(np.clip(val,-1+1e-12,1-1e-12))
            tot=np.bincount(self.ev,weights=ext,minlength=len(self.prior))
            q=.5*q+.5*np.clip(self.prior[self.ev]+tot[self.ev]-ext,-30,30)
        logits=np.clip(self.prior+tot,-30,30)
        return self._aggregate(1/(1+np.exp(logits)))
    def decode(self,syndrome,fallback):
        sy=np.asarray(syndrome,dtype=np.uint8)
        if sy.shape!=(self.joint_n,) or np.any(sy>1):raise ValueError("joint syndrome")
        target=sy[list(self.target)]
        original=int.from_bytes(np.packbits(target,bitorder="little").tobytes(),"little")
        cond=self.conditional_marginals(sy[list(self.opposite)])
        pp=cond[self.use];shift=set(int(j) for j in np.flatnonzero(pp>.5))
        d,l,_=self.geometry.path(shift);s=original^d
        for j in self.zeros:
            if cond[j]>.5:l^=self.keys[j][1]
        if not s:return l,True
        p=np.clip(np.minimum(pp,1-pp),1e-8,.499999)
        self.decoder.update_channel_probs(p)
        arr=np.fromiter((s>>j&1 for j in range(self.n)),dtype=np.uint8,count=self.n)
        bits=self._complete(arr,s,self.decoder)
        if bits is None:return fallback,False
        d2,l2,_=self.geometry.path(bits)
        if d2^d!=original:raise ArithmeticError("conditional recovery target syndrome")
        return l^l2,True
