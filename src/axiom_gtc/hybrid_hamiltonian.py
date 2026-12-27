"""Certified twisted product of commuting Pauli components with independent X spans."""
from collections import defaultdict
from math import sqrt,sin,cos,sinh,cosh,isfinite
import cmath
from axiom_gtc.exact_pauli_exponential import Pauli,clean,components,square
from axiom_gtc.parity_hamiltonian import ParitySectorHamiltonian

def insert(piv,x,z=0,tag=0):
    v=x;s=z;c=tag
    for k,(a,b,d) in sorted(piv.items(),reverse=True):
        if v>>k&1:v^=a;s^=b;c^=d
    if not v:return False,c
    piv[v.bit_length()-1]=(v,s,c);return True,c

def solve(piv,x):
    v=x;z=c=0
    for k,(a,b,d) in sorted(piv.items(),reverse=True):
        if v>>k&1:v^=a;z^=b;c^=d
    return None if v else (z,c)

def group_basis(g):
    p={};result=[]
    for q in sorted(g,key=lambda q:(q.x,q.z)):
        if q.x and insert(p,q.x,q.z)[0]:result.append(q)
    return result

def factor_groups(d):
    # Components of anticommutation commute with one another. Union only those
    # whose X spaces share a linear dependence (fundamental circuit tags).
    gs=components(d);parent=list(range(len(gs)));labels=[];allp={}
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,g in enumerate(gs):
        for p in group_basis(g):
            j=len(labels);labels.append(i);ok,dep=insert(allp,p.x,p.z,1<<j)
            if not ok:
                group_ids={labels[k] for k in range(len(labels)) if dep>>k&1}
                rr=min(root(k) for k in group_ids)
                for k in group_ids:parent[root(k)]=rr
    merged=defaultdict(list)
    for i,g in enumerate(gs):merged[root(i)].extend(g)
    return [sorted(g,key=lambda p:(p.x,p.z)) for _,g in sorted(merged.items())]

class HybridHamiltonian:
    def __init__(self,n,terms,initial=0,max_dimension=4096):
        if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n or type(max_dimension)!=int or not 1<=max_dimension<=4096:raise ValueError('domain/budget')
        if len(terms)>512:raise ValueError('term cap')
        d=clean([(Pauli(x,z),w) for w,x,z in terms]);
        if any(p.x>=1<<n or p.z>=1<<n or abs(w)>2**53 for p,w in d.items()):raise ValueError('mask/coefficient cap')
        self.n=n;self.initial=initial;self.d=d;self.norm_bound=sum(abs(w) for w in d.values());self.energy=0;self.groups=[];self.piv={};self.basis=[];self.cache=None
        # All zero-X terms that commute with every other term are constants on the reachable sector.
        mutable=dict(d)
        for p,w in d.items():
            if not p.x and not any(p.anticommutes(q) for q in d):
                self.energy+=w*(-1 if (p.z&initial).bit_count()&1 else 1);mutable.pop(p)
        gs=factor_groups(mutable)
        # Independent check of inter-group Pauli commutativity and direct-sum X rank.
        for i,g in enumerate(gs):
            if any(p.anticommutes(q) for p in g for gg in gs[i+1:] for q in gg):raise AssertionError('cross-group commutation')
            local=group_basis(g);basis_idx=[]
            for p in local:
                j=len(self.basis);self.basis.append((i,p));basis_idx.append(j)
                if not insert(self.piv,p.x,p.z,1<<j)[0]:raise AssertionError('dependent final components')
            sub={p:mutable[p] for p in g};sq=square(sub);r2=sq.pop(Pauli(0,0),0)
            if not sq and r2>0:
                coef=defaultdict(complex)
                for p,w in sub.items():coef[p.x]+=w*p.phase*(-1 if (p.z&initial).bit_count()&1 else 1)
                kind='scalar-square';engine=(r2,dict(coef));stored=len(coef)+1
            else:
                kind='parity-sector';engine=ParitySectorHamiltonian(n,[(w,p.x,p.z) for p,w in sub.items()],initial,max_dimension=max_dimension);stored=engine.dimension
            self.groups.append({'terms':sub,'basis':basis_idx,'route':kind,'engine':engine,'stored':stored})
    def certificate(self):
        return {'qubits':self.n,'initial':self.initial,'diagonal_energy':self.energy,'global_x_rank':len(self.basis),'support_upper_bound':1<<len(self.basis),'local_coefficients':sum(g['stored'] for g in self.groups),'sector_matrix_entries':sum(g['engine'].dimension**2 for g in self.groups if g['route']=='parity-sector'),'groups':[{'route':g['route'],'terms':[[w,p.x,p.z] for p,w in g['terms'].items()],'basis':[[self.basis[j][1].x,self.basis[j][1].z] for j in g['basis']],'local_coefficients':g['stored'],'rank':len(g['basis'])} for g in self.groups]}
    def prepare(self,t,imaginary=False):
        if type(t) not in (int,float) or not isfinite(t) or type(imaginary)!=bool:raise ValueError('time domain')
        if imaginary and abs(t)*self.norm_bound>700:raise ValueError('imaginary exponential overflow cap')
        if self.cache and self.cache[0:2]==(t,imaginary):return self.cache[2]
        vals=[]
        for g in self.groups:
            e=g['engine']
            if g['route']=='scalar-square':
                r2,coeff=e;r=sqrt(r2);a=cosh(t*r) if imaginary else cos(t*r);b=-sinh(t*r)/r if imaginary else -1j*sin(t*r)/r
                out={k:b*v for k,v in coeff.items()};out[0]=out.get(0,0)+a;vals.append(out)
            else:
                v=e.exponential(t,imaginary=imaginary);vals.append(dict(zip((w^self.initial for w in e.words),v)))
        scalar=cmath.exp((-t if imaginary else -1j*t)*self.energy);res=(vals,scalar);self.cache=(t,imaginary,res);return res
    def amplitude(self,word,t,imaginary=False):
        if type(word)!=int or not 0<=word<1<<self.n:raise ValueError('basis index')
        solved=solve(self.piv,word^self.initial)
        if solved is None:return 0j
        _,bits=solved;xs=[0]*len(self.groups);zs=[0]*len(xs)
        while bits:
            b=bits&-bits;bits^=b;i,p=self.basis[b.bit_length()-1];xs[i]^=p.x;zs[i]^=p.z
        vals,out=self.prepare(t,imaginary);previous_z=0
        for i,x in enumerate(xs):
            # Moving previous Pauli representative through this group yields the exact twist.
            out*=vals[i].get(x,0)*(-1 if (previous_z&x).bit_count()&1 else 1);previous_z^=zs[i]
            if not out:return 0j
        return complex(out)

    def _power_data(self,k):
        from math import comb
        if type(k)!=int or not 0<=k<=64:raise ValueError('power cap')
        cached=getattr(self,'_powers_cache',None)
        if cached and cached[0]==k:return cached[1]
        vals=[];phases=((1,0),(0,1),(-1,0),(0,-1))
        for g in self.groups:
            h=g['terms'];local=[]
            if g['route']=='scalar-square':
                r2,_=g['engine'];coeff=defaultdict(lambda:[0,0])
                for p,w in h.items():
                    a,b=phases[(p.x&p.z).bit_count()%4];s=-1 if (p.z&self.initial).bit_count()&1 else 1
                    coeff[p.x][0]+=s*w*a;coeff[p.x][1]+=s*w*b
                for d in range(k+1):
                    scale=r2**(d//2)
                    local.append({0:(scale,0)} if d%2==0 else {x:(scale*a,scale*b) for x,(a,b) in coeff.items()})
            else:
                current={0:(1,0)};local=[current]
                for _ in range(k):
                    out=defaultdict(lambda:[0,0])
                    for i,(a,b) in current.items():
                        for p,w in h.items():
                            u,v=phases[(p.x&p.z).bit_count()%4];s=-1 if (p.z&(self.initial^i)).bit_count()&1 else 1;j=p.x^i
                            out[j][0]+=s*w*(u*a-v*b);out[j][1]+=s*w*(u*b+v*a)
                    current={i:(a,b) for i,(a,b) in out.items() if a or b};local.append(current)
            vals.append(local)
        self._powers_cache=(k,vals);return vals
    def power_amplitude(self,word,k):
        from math import comb
        if type(word)!=int or not 0<=word<1<<self.n or type(k)!=int or not 0<=k<=64:raise ValueError('basis/power domain')
        solved=solve(self.piv,word^self.initial)
        if solved is None:return (0,0)
        _,bits=solved;xs=[0]*len(self.groups);zs=[0]*len(xs)
        while bits:
            b=bits&-bits;bits^=b;i,p=self.basis[b.bit_length()-1];xs[i]^=p.x;zs[i]^=p.z
        vals=self._power_data(k);dp=[(self.energy**i,0) for i in range(k+1)];previous_z=0;sign=1
        for i,x in enumerate(xs):
            sign*=(-1 if (previous_z&x).bit_count()&1 else 1);previous_z^=zs[i]
            new=[]
            for d in range(k+1):
                a=b=0
                for j in range(d+1):
                    u,v=dp[d-j];r,s=vals[i][j].get(x,(0,0));c=comb(d,j);a+=c*(u*r-v*s);b+=c*(u*s+v*r)
                new.append((a,b))
            dp=new
        a,b=dp[k];return sign*a,sign*b
