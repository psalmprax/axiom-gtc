"""Hierarchy: factor dependency matroid clusters; sum only local nullspaces."""
from collections import defaultdict
from math import comb,isfinite
import cmath
from axiom_gtc.exact_pauli_exponential import Pauli,clean
from .hybrid_hamiltonian import factor_groups,group_basis,insert,solve,HybridHamiltonian
from .quotient_hamiltonian import QuotientHamiltonian

class HierarchicalQuotientHamiltonian:
    def __init__(self,n,terms,initial=0,max_dimension=4096,max_nullity=12,work_cap=5_000_000):
        if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n or len(terms)>512 or type(work_cap)!=int or not 1<=work_cap<=50_000_000:raise ValueError('domain/budget')
        d=clean([(Pauli(x,z),w) for w,x,z in terms]);
        if any(p.x>=1<<n or p.z>=1<<n or abs(w)>2**53 for p,w in d.items()):raise ValueError('mask/coefficient cap')
        self.n=n;self.initial=initial;self.d=d;self.norm_bound=sum(abs(w) for w in d.values());self.energy=0;self.groups=[];self.piv={};self.basis=[];self.work_cap=work_cap
        mutable=dict(d)
        for p,w in d.items():
            if not p.x and not any(p.anticommutes(q) for q in d):self.energy+=w*(-1 if (p.z&initial).bit_count()&1 else 1);mutable.pop(p)
        gs=factor_groups(mutable)
        for i,g in enumerate(gs):
            if any(p.anticommutes(q) for p in g for gg in gs[i+1:] for q in gg):raise AssertionError('component commutation')
            local=group_basis(g)
            for p in local:
                j=len(self.basis);self.basis.append((i,p))
                if not insert(self.piv,p.x,p.z,1<<j)[0]:raise AssertionError('cluster independence')
            tt=[(mutable[p],p.x,p.z) for p in g];q=QuotientHamiltonian(n,tt,initial,max_dimension,max_nullity,work_cap);self.groups.append(q)
        self.work=sum((1<<len(q.null))*max(1,len(q.groups)) for q in self.groups)
        if self.work>work_cap:raise ValueError('aggregate branch work cap')
    def certificate(self):
        cc=[q.certificate() for q in self.groups];return {'qubits':self.n,'initial':self.initial,'diagonal_energy':self.energy,'global_x_rank':len(self.basis),'support_upper_bound':1<<len(self.basis),'total_nullity':sum(c['nullity'] for c in cc),'max_cluster_nullity':max((c['nullity'] for c in cc),default=0),'sum_cluster_branches':sum(c['decompositions_per_reachable_target'] for c in cc),'naive_global_branches':1<<sum(c['nullity'] for c in cc),'local_coefficients':sum(c['local_coefficients'] for c in cc),'clusters':cc}
    def _shifts(self,word):
        if type(word)!=int or not 0<=word<1<<self.n:raise ValueError('basis index')
        sol=solve(self.piv,word^self.initial)
        if sol is None:return None
        _,bits=sol;xs=[0]*len(self.groups);zs=[0]*len(xs)
        while bits:
            b=bits&-bits;bits^=b;i,p=self.basis[b.bit_length()-1];xs[i]^=p.x;zs[i]^=p.z
        return xs,zs
    def amplitude(self,word,t,imaginary=False):
        if type(t) not in (int,float) or not isfinite(t) or type(imaginary)!=bool:raise ValueError('time domain')
        if imaginary and abs(t)*self.norm_bound>700:raise ValueError('imaginary exponential overflow cap')
        sh=self._shifts(word)
        if sh is None:return 0j
        xs,zs=sh;out=cmath.exp((-t if imaginary else -1j*t)*self.energy);previous_z=0
        for i,x in enumerate(xs):
            out*=self.groups[i].amplitude(self.initial^x,t,imaginary)*(-1 if (previous_z&x).bit_count()&1 else 1);previous_z^=zs[i]
            if not out:return 0j
        return out
    def power_amplitude(self,word,k):
        if type(k)!=int or not 0<=k<=64 or self.work*(k+1)**3>self.work_cap:raise ValueError('power cap')
        sh=self._shifts(word)
        if sh is None:return (0,0)
        xs,zs=sh;dp=[(self.energy**i,0) for i in range(k+1)];previous_z=0;sign=1
        for i,x in enumerate(xs):
            sign*=(-1 if (previous_z&x).bit_count()&1 else 1);previous_z^=zs[i];q=self.groups[i];local=[q.power_amplitude(self.initial^x,j) for j in range(k+1)];new=[]
            for d in range(k+1):
                a=b=0
                for j in range(d+1):
                    u,v=dp[d-j];r,s=local[j];c=comb(d,j);a+=c*(u*r-v*s);b+=c*(u*s+v*r)
                new.append((a,b))
            dp=new
        a,b=dp[k];return sign*a,sign*b
