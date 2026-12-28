"""Exact shared-product DAG for continuum phase polynomials, with VJP.

Repeated trig factors (including 64-wire parameter tying) are shared by
symbolic multiset pair replacement. A separate integer exponent replay
checks every output monomial. No greedy optimality claim.
"""
from collections import Counter
import ctypes as C
from pathlib import Path
import numpy as np


def compile_dag(plan):
    nbase=2*plan.angle_count
    paths=[()]
    for p,v in plan.nodes:paths.append(tuple(sorted(paths[p]+(v+1,))))
    keys=sorted(set(paths[e] for e,o,c in plan.terms))
    current={key:list(key) for key in keys}
    nodes=[];known={}
    while any(len(v)>1 for v in current.values()):
        frequencies=Counter()
        for vals in current.values():
            if len(vals)<2:continue
            cnt=Counter(vals);types=sorted(cnt)
            for i,a in enumerate(types):
                if cnt[a]>=2:frequencies[a,a]+=cnt[a]//2
                for b in types[i+1:]:frequencies[a,b]+=min(cnt[a],cnt[b])
        if not frequencies:raise ArithmeticError("DAG compilation stalled")
        pair=min(frequencies,key=lambda p:(-frequencies[p],p))
        a,b=pair
        if pair not in known:
            known[pair]=nbase+1+len(nodes);nodes.append(pair)
        index=known[pair]
        for key,vals in current.items():
            cnt=Counter(vals)
            count=cnt[a]//2 if a==b else min(cnt[a],cnt[b])
            if count:
                cnt[a]-=count;cnt[b]-=count;cnt[index]+=count
                current[key]=sorted(cnt.elements())
    ends={key:vals[0] if vals else 0 for key,vals in current.items()}
    terms=tuple((ends[paths[e]],o,c) for e,o,c in plan.terms)
    # Independent exponent-vector replay (variables are 1-based).
    exponents=[np.zeros(nbase,dtype=np.int32)]
    exponents.extend(np.eye(nbase,dtype=np.int32))
    for a,b in nodes:
        if max(a,b)>=len(exponents):raise ArithmeticError("cyclic product plan")
        exponents.append(exponents[a]+exponents[b])
    for key,end in ends.items():
        expected=np.bincount(key,minlength=nbase+1)[1:]
        if not np.array_equal(exponents[end],expected):raise ArithmeticError("product exponent mismatch")
    return tuple(nodes),terms


class PhaseProductDAG:
    def __init__(self,plan,library=None):
        self.plan=plan;self.nodes,self.terms=compile_dag(plan)
        self.angle_count=plan.angle_count;self.nout=len(plan.observables);self.lib=None
        if library is not None:
            if len(self.nodes)>1024 or len(self.terms)>4096:raise ValueError("native DAG cap")
            self.left=np.ascontiguousarray([a for a,b in self.nodes],dtype=np.uint16)
            self.right=np.ascontiguousarray([b for a,b in self.nodes],dtype=np.uint16)
            self.ends=np.ascontiguousarray([e for e,o,c in self.terms],dtype=np.uint16)
            self.outputs=np.ascontiguousarray([o for e,o,c in self.terms],dtype=np.uint16)
            self.signs=np.ascontiguousarray([c for e,o,c in self.terms],dtype=np.int16)
            self.lib=C.CDLL(str(Path(library).resolve()));self.fn=self.lib.phase_dag
            self.fn.argtypes=[C.c_size_t,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]
            self.fn.restype=C.c_int

    def evaluate(self,a,upstream=None):
        a=np.ascontiguousarray(a,dtype=float)
        if a.ndim!=2 or a.shape[1]!=self.angle_count or not 1<=len(a)<=1024 or not np.isfinite(a).all():
            raise ValueError("angle domain")
        if upstream is not None:
            upstream=np.ascontiguousarray(upstream,dtype=float)
            if upstream.shape!=(len(a),self.nout) or not np.isfinite(upstream).all():
                raise ValueError("upstream domain")
        if self.lib is not None:
            out=np.empty((len(a),self.nout));da=None if upstream is None else np.empty_like(a)
            ptr=lambda v:None if v is None else v.ctypes.data
            if self.fn(len(a),self.angle_count,self.nout,ptr(a),len(self.nodes),ptr(self.left),ptr(self.right),
                len(self.terms),ptr(self.ends),ptr(self.outputs),ptr(self.signs),ptr(upstream),ptr(out),ptr(da)):
                raise RuntimeError("native product DAG rejected plan")
            return out if upstream is None else (out,da)
        nbase=2*self.angle_count
        values=np.empty((1+nbase+len(self.nodes),len(a)));values[0]=1
        values[1:1+nbase]=np.stack((np.sin(a),np.cos(a)),axis=2).reshape(len(a),nbase).T
        for i,(l,r) in enumerate(self.nodes,nbase+1):values[i]=values[l]*values[r]
        out=np.zeros((len(a),self.nout))
        for end,j,c in self.terms:out[:,j]+=c*values[end]
        if upstream is None:return out
        adj=np.zeros_like(values)
        for end,j,c in self.terms:adj[end]+=c*upstream[:,j]
        for j in reversed(range(nbase+1,len(values))):
            l,r=self.nodes[j-nbase-1]
            adj[l]+=adj[j]*values[r];adj[r]+=adj[j]*values[l]
        da=adj[1:1+nbase:2].T*np.cos(a)-adj[2:1+nbase:2].T*np.sin(a)
        return out,da
