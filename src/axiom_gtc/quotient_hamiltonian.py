"""Interference-aware nullspace quotient for commuting Pauli components.
Retain distinct components even with dependent X spaces; sum all low-nullity paths.
"""
from collections import defaultdict
from math import sqrt,isfinite,comb
import cmath
from axiom_gtc.exact_pauli_exponential import Pauli,clean,components,square
from axiom_gtc.parity_hamiltonian import ParitySectorHamiltonian
from .hybrid_hamiltonian import HybridHamiltonian,insert,solve,group_basis

class QuotientHamiltonian(HybridHamiltonian):
    def __init__(self,n,terms,initial=0,max_dimension=4096,max_nullity=12,work_cap=5_000_000):
        if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n or type(max_dimension)!=int or not 1<=max_dimension<=4096:raise ValueError('domain/budget')
        if type(max_nullity)!=int or not 0<=max_nullity<=16 or type(work_cap)!=int or not 1<=work_cap<=50_000_000 or len(terms)>512:raise ValueError('nullity/term budget')
        d=clean([(Pauli(x,z),w) for w,x,z in terms]);
        if any(p.x>=1<<n or p.z>=1<<n or abs(w)>2**53 for p,w in d.items()):raise ValueError('mask/coefficient cap')
        self.n=n;self.initial=initial;self.d=d;self.norm_bound=sum(abs(w) for w in d.values());self.energy=0;self.groups=[];self.piv={};self.basis=[];self.null=[];self.cache=None;self.work_cap=work_cap
        mutable=dict(d)
        for p,w in d.items():
            if not p.x and not any(p.anticommutes(q) for q in d):
                self.energy+=w*(-1 if (p.z&initial).bit_count()&1 else 1);mutable.pop(p)
        gs=components(mutable)
        for i,g in enumerate(gs):
            if any(p.anticommutes(q) for p in g for gg in gs[i+1:] for q in gg):raise AssertionError('component commutation')
            local=group_basis(g);basis_idx=[]
            for p in local:
                j=len(self.basis);self.basis.append((i,p));basis_idx.append(j)
                ok,dep=insert(self.piv,p.x,p.z,1<<j)
                if not ok:self.null.append(dep)
            if len(self.null)>max_nullity:raise ValueError('nullity cap')
            sub={p:mutable[p] for p in g};sq=square(sub);r2=sq.pop(Pauli(0,0),0)
            if not sq and r2>0:
                coef=defaultdict(complex)
                for p,w in sub.items():coef[p.x]+=w*p.phase*(-1 if (p.z&initial).bit_count()&1 else 1)
                kind='scalar-square';engine=(r2,dict(coef));stored=len(coef)+1
            else:
                kind='parity-sector';engine=ParitySectorHamiltonian(n,[(w,p.x,p.z) for p,w in sub.items()],initial,max_dimension=max_dimension);stored=engine.dimension
            self.groups.append({'terms':sub,'basis':basis_idx,'route':kind,'engine':engine,'stored':stored})
        if (1<<len(self.null))*max(1,len(self.groups))>work_cap:raise ValueError('branch work cap')
        # Independent exact check: kernel generators are independent via highest unique dependent column, and map to zero.
        kp={}
        for v in self.null:
            x=0;m=v
            while m:b=m&-m;m^=b;x^=self.basis[b.bit_length()-1][1].x
            if x or not insert(kp,v)[0]:raise AssertionError('invalid kernel witness')
        if len(self.basis)-len(self.piv)!=len(self.null):raise AssertionError('rank-nullity')
        self.deltas=[]
        for v in self.null:
            xs,zs=self._group_shifts(v);self.deltas.append([(i,x,z) for i,(x,z) in enumerate(zip(xs,zs)) if x or z])
    def certificate(self):
        r=super().certificate();r['global_x_rank']=len(self.piv);r['support_upper_bound']=1<<len(self.piv);r['local_x_rank_sum']=len(self.basis);r['nullity']=len(self.null);r['kernel_relation_masks']=self.null;r['decompositions_per_reachable_target']=1<<len(self.null);r['scope']='commuting components, exact binary-kernel enumeration, numeric coefficients for real/imaginary exponential';return r
    def _group_shifts(self,bits):
        xs=[0]*len(self.groups);zs=[0]*len(xs)
        while bits:
            b=bits&-bits;bits^=b;i,p=self.basis[b.bit_length()-1];xs[i]^=p.x;zs[i]^=p.z
        return xs,zs
    def branches(self,word):
        if type(word)!=int or not 0<=word<1<<self.n:raise ValueError('basis index')
        s=solve(self.piv,word^self.initial)
        if s is None:return
        _,bits=s;xs,zs=self._group_shifts(bits);last=0
        for k in range(1<<len(self.null)):
            gray=k^(k>>1)
            if k:
                j=(last^gray).bit_length()-1
                for i,x,z in self.deltas[j]:xs[i]^=x;zs[i]^=z
            last=gray
            yield xs,zs
    def amplitude(self,word,t,imaginary=False):
        vals,scalar=self.prepare(t,imaginary);s=[]
        for xs,zs in self.branches(word):
            out=1+0j;previous_z=0
            for i,x in enumerate(xs):
                out*=vals[i].get(x,0)*(-1 if (previous_z&x).bit_count()&1 else 1);previous_z^=zs[i]
                if not out:break
            s.append(out)
        # Stable summation handles destructive interference between distinct paths.
        from math import fsum
        return scalar*complex(fsum(v.real for v in s),fsum(v.imag for v in s))
    def power_amplitude(self,word,k):
        if type(k)!=int or not 0<=k<=64:raise ValueError('power cap')
        if (1<<len(self.null))*max(1,len(self.groups))*(k+1)**2>self.work_cap:raise ValueError('power branch work cap')
        vals=self._power_data(k);total_a=total_b=0
        for xs,zs in self.branches(word):
            dp=[(self.energy**i,0) for i in range(k+1)];previous_z=0;sign=1
            for i,x in enumerate(xs):
                sign*=(-1 if (previous_z&x).bit_count()&1 else 1);previous_z^=zs[i];new=[]
                for d in range(k+1):
                    a=b=0
                    for j in range(d+1):
                        u,v=dp[d-j];r,s=vals[i][j].get(x,(0,0));c=comb(d,j);a+=c*(u*r-v*s);b+=c*(u*s+v*r)
                    new.append((a,b))
                dp=new
            a,b=dp[k];total_a+=sign*a;total_b+=sign*b
        return total_a,total_b
