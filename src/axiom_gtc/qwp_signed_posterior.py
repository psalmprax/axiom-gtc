"""Incremental log-characteristic state for categorical XOR fault models.

For one logical observable, the signed syndrome marginal d=P(s,0)-P(s,1)
alone determines Bayes decoding. Evaluate the logical Walsh character at 1:
the transform has 2**n entries rather than 2**(n+1). All calculations are
float64; exact rational proofs are separate. No learned parameters.
"""
from collections import Counter
from fractions import Fraction
import math
import numpy as np
from .hardware_posterior import fwht
from .exact_logical_mass import exact_logical_mass

def canonical(loc,bits):
    merged={}
    for m,p in loc:
        if type(m)is not int or not 0<=m<1<<bits:raise ValueError("signature")
        if isinstance(p,bool) or not isinstance(p,(int,float,Fraction)) or not math.isfinite(float(p)) or not 0<=p<=1:raise ValueError("probability")
        p=Fraction(p)
        if p:merged[m]=merged.get(m,Fraction())+p
    if sum(merged.values())>1:raise ValueError("simplex")
    return tuple(sorted((m,p) for m,p in merged.items() if m))

def log_factor(key):
    # Explicit independent basis coordinates for rank <= four.
    coords={0:0}
    for mask,p in key:
        if mask not in coords:
            k=len(coords);coords.update({m^mask:i+k for m,i in list(coords.items())})
            if len(coords)>16:raise ValueError("local rank budget")
    mass=np.zeros(len(coords));mass[0]=float(1-sum(p for _,p in key))
    for m,p in key:mass[coords[m]]=float(p)
    chi=fwht(mass)
    if np.min(chi)<=0:raise ValueError("nonpositive characteristic")
    terms=fwht(np.log(chi))/len(chi)
    return {m:float(terms[i]) for m,i in coords.items()}

class IncrementalWalsh:
    def __init__(self,n,locs):
        if type(n)is not int or not 0<=n<=24:raise ValueError("syndrome dimension")
        self.n=n;self.counts=Counter();self.coeff={};self.cache={}
        self.replace(locs)
    def replace(self,locations):
        return self.replace_counts(Counter(canonical(loc,self.n+1) for loc in locations))
    def replace_counts(self,new):
        if not isinstance(new,Counter) or any(type(c)is not int or c<1 or canonical(k,self.n+1)!=k for k,c in new.items()):raise ValueError("canonical counts")
        changes=Counter(new);changes.subtract(self.counts)
        return self._commit(new,changes)
    def patch(self,updates):
        """Apply explicit (old alternatives, new alternatives, multiplicity) changes.
        The old multiset identity is a content lease. No full rescan is needed.
        """
        delta=Counter();removed=Counter()
        for old,new,count in updates:
            if type(count)is not int or count<1:raise ValueError("multiplicity")
            a=canonical(old,self.n+1);b=canonical(new,self.n+1)
            removed[a]+=count;delta[a]-=count;delta[b]+=count
        if any(c>self.counts[k] for k,c in removed.items()):raise ValueError("fault lease mismatch")
        updated=Counter(self.counts);updated.update(delta)
        if any(c<0 for c in updated.values()):raise ValueError("fault lease mismatch")
        updated=+updated
        return self._commit(updated,delta)
    def _commit(self,new,changes):
        coeff=self.coeff.copy();pending={};calc=0
        for key,d in changes.items():
            if not d:continue
            if key not in self.cache:
                pending[key]=log_factor(key);calc+=1
            terms=self.cache.get(key,pending.get(key))
            for m,t in terms.items():coeff[m]=coeff.get(m,0.)+d*t
        # Commit only after every replacement validates; same model can return
        # to an earlier state without multiplying large dense arrays.
        self.cache.update(pending);self.coeff={m:t for m,t in coeff.items() if t!=0.}
        self.counts=Counter(new)
        # Cache bounded to a multiple of active unique factors.
        if len(self.cache)>4*max(1,len(new)):self.cache={k:self.cache[k] for k in new}
        return dict(changed_locations=sum(abs(d) for d in changes.values()),unique_recomputed=calc,total_locations=sum(new.values()),active_coefficients=len(self.coeff))
    def transform(self,logical=1,selected=None):
        if logical not in (0,1):raise ValueError("logical character")
        ids=list(range(self.n)) if selected is None else list(selected)
        if any(type(i)is not int or not 0<=i<self.n for i in ids) or len(set(ids))!=len(ids):raise ValueError("projection")
        a=np.zeros(1<<len(ids),dtype=np.float64)
        full=ids==list(range(self.n))
        for m,v in self.coeff.items():
            i=m&((1<<self.n)-1) if full else sum(((m>>q)&1)<<j for j,q in enumerate(ids))
            a[i]+=v*(-1 if logical and m>>self.n else 1)
        fwht(a)
        if np.max(a)>1e-8:raise ValueError("log characteristic")
        np.exp(a,out=a);fwht(a);a/=len(a)
        if not np.isfinite(a).all() or np.sum(np.abs(a))>1+1e-7:raise ValueError("signed mass")
        if not logical and (abs(float(a.sum())-1)>1e-7 or a.min()<-1e-9):raise ValueError("syndrome mass")
        return a
    def exact_decision(self, selected=None, **budgets):
        """Independent bounded rational certificate, without Walsh subtraction.

        The exact path may refuse a model that the numerical path accepts.
        It never returns a truncated, underflowed or rounded failure value.
        """
        locations = (key for key, count in self.counts.items() for _ in range(count))
        return exact_logical_mass(locations, self.n, selected, **budgets)

    def decision(self,selected=None):
        d=self.transform(1,selected)
        return (d<0).astype(np.uint8),max(0.,(1.-float(np.abs(d).sum()))/2)

def ratio_kernel(old,new,n,logical=1):
    """Small XOR convolution that changes one local factor in a signed table.

    Fourier transforms are restricted to the union of the local signature
    spans after fixing the logical character. This ratio is generally signed,
    not a probability distribution. Valid only for strictly positive local
    characteristics, checked by log_factor. Rebuild periodically to bound
    numerical drift empirically.
    """
    if type(n)is not int or not 0<=n<=24 or logical not in (0,1):raise ValueError("dimension")
    a=log_factor(canonical(old,n+1));b=log_factor(canonical(new,n+1));terms={}
    for m in set(a)|set(b):
        k=m&((1<<n)-1);terms[k]=terms.get(k,0.)+(b.get(m,0.)-a.get(m,0.))*(-1 if logical and m>>n else 1)
    coords={0:0}
    for k in terms:
        if k not in coords:
            l=len(coords);coords.update({j^k:i+l for j,i in list(coords.items())})
            if len(coords)>256:raise ValueError("ratio span budget")
    v=np.zeros(len(coords))
    for k,t in terms.items():v[coords[k]]=t
    fwht(v);np.exp(v,out=v);fwht(v);v/=len(v)
    if not np.isfinite(v).all():raise ValueError("ratio kernel")
    return np.array(list(coords),dtype=np.uint32),np.array([v[i] for i in coords.values()],dtype=np.float64)
