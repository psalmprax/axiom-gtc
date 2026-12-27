"""Certified signed Walsh contraction of commuting Pauli Hamiltonians.

This route replaces enumeration of either physical support or nullspace paths
with bounded-width elimination of a dual binary factor graph. The exact
orbit certificate handles arbitrary commuting X/Y/Z words and computational
basis initial states. Real/imaginary exponentials use complex128, while
integer powers use arbitrary precision exact binomial products.
"""
from collections import defaultdict
from itertools import combinations
from math import comb, isfinite
import numpy as np
from .exact_pauli_exponential import Pauli, clean
from .hybrid_hamiltonian import insert, solve


def _indices(mask):
    while mask:
        bit=mask & -mask;mask^=bit;yield bit.bit_length()-1


def _phase_exp(basis, bits, initial):
    word=initial;k=0
    for i in _indices(bits):
        p=basis[i];k+=(p.x&p.z).bit_count()+2*(p.z&word).bit_count();word^=p.x
    return word,k%4


def _chart(d,initial,key):
    ordered=sorted(d,key=key) if key else list(d);basis=[];piv={}
    for p in ordered:
        if p.x and insert(piv,p.x,0,1<<len(basis))[0]:basis.append(p)
    merged=defaultdict(int);certificate=[]
    for p,w in d.items():
        coordinates=solve(piv,p.x)
        if coordinates is None:raise AssertionError('basis does not span admitted terms')
        _,c=coordinates;v,k=_phase_exp(basis,c,initial)
        l=((p.x&p.z).bit_count()+2*(p.z&initial).bit_count())%4
        if v!=initial^p.x or (l-k)%2:raise AssertionError('non-real orbit character')
        sign=1 if (l-k)%4==0 else -1
        merged[tuple(_indices(c))]+=sign*w;certificate.append((w,p.x,p.z,c,sign))
    return basis,piv,{s:w for s,w in merged.items() if w},certificate


def _elimination(rank,scopes,max_width,strategy='minfill'):
    """Deterministic min-fill elimination, width counts all live factor variables."""
    neighbors=[set() for _ in range(rank)]
    for s in scopes:
        if len(s)>max_width:raise ValueError('factor width cap')
        for a,b in combinations(s,2):neighbors[a].add(b);neighbors[b].add(a)
    rem=set(range(rank));order=[];width=0
    while rem:
        def score(v):
            ns=neighbors[v];missing=sum(b not in neighbors[a] for a,b in combinations(ns,2))
            return (missing,len(ns),v)
        if strategy=='forward':v=min(rem)
        elif strategy=='reverse':v=max(rem)
        elif strategy=='mindegree':v=min(rem,key=lambda j:(len(neighbors[j]),j))
        else:v=min(rem,key=score)
        ns=neighbors[v];width=max(width,len(ns)+1)
        if width>max_width:raise ValueError('elimination width cap')
        for a,b in combinations(ns,2):neighbors[a].add(b);neighbors[b].add(a)
        for a in ns:neighbors[a].remove(v)
        rem.remove(v);order.append(v)
    return order,width


def _plan(rank,scopes,order):
    active={i:s for i,s in enumerate(scopes)};plan=[];next_id=len(scopes)
    for v in order:
        bucket=[i for i,s in active.items() if v in s]
        union=tuple(sorted({v}|{x for i in bucket for x in active[i]}));out=tuple(x for x in union if x!=v)
        plan.append((v,union,tuple((i,active.pop(i)) for i in bucket),out,next_id))
        active[next_id]=out;next_id+=1
    if any(active.values()):raise AssertionError('uncontracted Walsh variables')
    return plan,tuple(active)


class SignedWalshHamiltonian:
    def __init__(self,n,terms,initial=0,max_width=12,max_terms=512,table_cap=1_000_000):
        if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n:raise ValueError('domain')
        if type(max_width)!=int or not 1<=max_width<=16 or type(table_cap)!=int or not 1<=table_cap<=8_000_000:raise ValueError('width/work cap')
        terms=list(terms)
        if len(terms)>max_terms:raise ValueError('term cap')
        d=clean([(Pauli(x,z),w) for w,x,z in terms]);self.norm_bound=sum(abs(w) for w in d.values())
        if any(p.x>=1<<n or p.z>=1<<n or abs(w)>2**53 for p,w in d.items()):raise ValueError('mask/coefficient cap')
        if any(p.anticommutes(q) for i,p in enumerate(d) for q in list(d)[i+1:]):raise ValueError('noncommuting Pauli route refused')
        candidates=[];errors=[]
        keys=[('input-order',None),('sparse-X',lambda p:(p.x.bit_count(),p.x,p.z)),('sparse-Pauli',lambda p:((p.x|p.z).bit_count(),p.x,p.z))]
        # Avoid duplicate charts; selecting a chart does not inspect amplitudes.
        seen=set()
        for name,key in keys:
            b,p,s,c=_chart(d,initial,key);bs=tuple(b)
            if bs in seen:continue
            seen.add(bs)
            for strategy in ('forward','reverse','minfill','mindegree'):
                try:
                    order,width=_elimination(len(b),s,max_width,strategy);plan,final=_plan(len(b),list(s),order)
                    work=sum(2**len(u)*max(1,len(bucket)) for _,u,bucket,_,_ in plan)+sum(2**len(x) for x in s)
                    if work>table_cap:raise ValueError('contraction work cap')
                except ValueError as exc:errors.append(str(exc));continue
                candidates.append((work,width,name,b,p,s,c,plan,final,strategy))
                # Forward local path already hits the minimum nontrivial width;
                # no need to compare elimination order or less local charts.
                if width<=2 and work<=20*max(1,len(b)):break
            if candidates and candidates[-1][2]==name and candidates[-1][1]<=2 and candidates[-1][0]<=20*max(1,len(b)):break
        if not candidates:raise ValueError('no bounded-width Walsh chart: '+', '.join(errors))
        work,width,name,b,p,s,c,plan,final,strategy=min(candidates,key=lambda x:(x[0],x[1],x[2]))
        self.n=n;self.initial=initial;self.d=d;self.basis=b;self.piv=p;self.scopes=list(s);self.weights=list(s.values());self.sign_certificate=c;self.plan=plan;self.final=final;self.width=width;self.work=work;self.chart=name;self.strategy=strategy;self.table_cap=table_cap
        from .walsh_certificate import verify_walsh_certificate
        if not verify_walsh_certificate(n,terms,initial,self.certificate()):raise AssertionError('independent Walsh certificate verification failed')
    def certificate(self):
        # Number of original coherent subsets is a bound; duplicates cancelled by clean.
        m=sum(bool(p.x) for p in self.d);r=len(self.basis)
        return {'qubits':self.n,'initial':self.initial,'global_x_rank':r,'nonzero_x_terms':m,'nullity':m-r,'support_upper_bound':1<<r,'coherent_paths_per_reachable_target':1<<(m-r),'max_live_variables':self.width,'contraction_work_per_query':self.work,'chart':self.chart,'elimination':self.strategy,'elimination_order':[p[0] for p in self.plan],'basis':[[p.x,p.z] for p in self.basis],'signed_coordinate_terms':[list(t) for t in self.sign_certificate],'effective_factors':[[list(s),w] for s,w in zip(self.scopes,self.weights)],'scope':'commuting Pauli operators on one computational-basis initial state; bounded-width signed Walsh contraction'}
    def _coordinate(self,word):
        if type(word)!=int or not 0<=word<1<<self.n:raise ValueError('basis index')
        q=solve(self.piv,word^self.initial)
        if q is None:return None
        _,c=q;v,k=_phase_exp(self.basis,c,self.initial)
        if v!=word:raise AssertionError('output coordinate')
        return c,k
    @staticmethod
    def _signs(scope):
        return np.array([1 if i.bit_count()%2==0 else -1 for i in range(1<<len(scope))],dtype=np.int8).reshape((2,)*len(scope))
    def _eval_batch(self,coords,t,imaginary):
        b=len(coords);values={i:np.exp((-t if imaginary else -1j*t)*w*self._signs(s)).reshape((1,)+(2,)*len(s)) for i,(s,w) in enumerate(zip(self.scopes,self.weights))}
        for v,union,bucket,out,j in self.plan:
            product=np.ones((b,)+(2,)*len(union),dtype=np.complex128)
            for i,s in bucket:product*=values.pop(i).reshape((-1,)+tuple(2 if a in s else 1 for a in union))
            ax=1+union.index(v);sign=np.array([1 if not c>>v&1 else -1 for c in coords]).reshape((b,)+(1,)*len(out))
            values[j]=.5*(np.take(product,0,axis=ax)+sign*np.take(product,1,axis=ax))
        result=np.ones(b,dtype=np.complex128)
        for i in self.final:result*=values[i].reshape(-1)
        return result
    def amplitudes(self,words,t,imaginary=False):
        if type(t) not in (int,float) or not isfinite(t) or type(imaginary)!=bool:raise ValueError('time domain')
        if imaginary and abs(t)*self.norm_bound>700:raise ValueError('imaginary exponential overflow cap')
        words=list(words);data=[self._coordinate(w) for w in words];result=np.zeros(len(words),complex);valid=[i for i,d in enumerate(data) if d is not None]
        # A query batch cannot defeat the same bounded-width memory cap.
        batch=min(256,max(1,self.table_cap//max(1,self.work)))
        for j in range(0,len(valid),batch):
            idx=valid[j:j+batch];q=[data[i] for i in idx];result[idx]=self._eval_batch([a for a,_ in q],t,imaginary)*np.array([(1j)**k for _,k in q])
        return result
    def amplitude(self,word,t,imaginary=False):return complex(self.amplitudes([word],t,imaginary)[0])
    @staticmethod
    def _polyprod(a,b,k):
        shape=np.broadcast_shapes(a.shape[:-1],b.shape[:-1]);out=np.zeros(shape+(k+1,),dtype=object)
        for d in range(k+1):
            for j in range(d+1):out[...,d]+=comb(d,j)*a[...,j]*b[...,d-j]
        return out
    def power_amplitude(self,word,k):
        if type(k)!=int or not 0<=k<=64:raise ValueError('power cap')
        if self.work*(k+1)**2>50_000_000:raise ValueError('power contraction work cap')
        coord=self._coordinate(word)
        if coord is None:return 0,0
        c,phase=coord;values={}
        for i,(s,w) in enumerate(zip(self.scopes,self.weights)):
            a=np.empty((2,)*len(s)+(k+1,),dtype=object)
            for pos,sign in enumerate(self._signs(s).reshape(-1)):a.reshape((-1,k+1))[pos]=[(int(sign)*w)**d for d in range(k+1)]
            values[i]=a
        for v,union,bucket,out,j in self.plan:
            product=np.zeros((1,)*len(union)+(k+1,),dtype=object);product[...,0]=1
            for i,s in bucket:product=self._polyprod(product,values.pop(i).reshape(tuple(2 if a in s else 1 for a in union)+(k+1,)),k)
            # Even a canceled chart coordinate requires summing both character values.
            product=np.broadcast_to(product,(2,)*len(union)+(k+1,));ax=union.index(v);values[j]=np.take(product,0,axis=ax)+(-1 if c>>v&1 else 1)*np.take(product,1,axis=ax)
        total=np.array([1]+[0]*k,dtype=object)
        for i in self.final:total=self._polyprod(total,values[i],k)
        value,rem=divmod(int(total[k]),1<<len(self.basis))
        if rem:raise AssertionError('Walsh divisibility violation')
        return ((value,0),(0,value),(-value,0),(0,-value))[phase]
