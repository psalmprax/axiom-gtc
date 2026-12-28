"""Packed train-only suffix memory and calibrated hierarchical prediction.

Exact count tables, budgeted by conditional information vs parent context;
Witten-Bell or absolute discount with separate calibration/selection folds.
No target leakage or retrieval from validation/test labels.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

V=27
@dataclass
class Table:
    keys:np.ndarray
    offsets:np.ndarray
    symbols:np.ndarray
    counts:np.ndarray
    @property
    def nbytes(self):return sum(x.nbytes for x in (self.keys,self.offsets,self.symbols,self.counts))
    def dense(self,keys):
        keys=np.asarray(keys,np.uint64);out=np.zeros((len(keys),V),dtype=np.float64)
        if not len(self.keys):return out
        rows=np.searchsorted(self.keys,keys);valid=rows<len(self.keys);valid[valid]&=self.keys[rows[valid]]==keys[valid]
        ii=np.flatnonzero(valid);rr=rows[ii];lengths=self.offsets[rr+1]-self.offsets[rr]
        if len(ii):
            r=np.repeat(ii,lengths);starts=np.repeat(self.offsets[rr],lengths);prefix=np.repeat(np.cumsum(lengths,dtype=np.int64)-lengths,lengths);j=starts+np.arange(int(lengths.sum()))-prefix;out[r,self.symbols[j]]=self.counts[j]
        return out
    def subset(self,mask):
        rows=np.flatnonzero(mask);lengths=self.offsets[rows+1]-self.offsets[rows];ends=np.r_[0,np.cumsum(lengths,dtype=np.uint32)].astype(np.uint32)
        src=np.repeat(self.offsets[rows],lengths)+np.arange(int(lengths.sum()))-np.repeat(ends[:-1],lengths)
        return Table(self.keys[rows],ends,self.symbols[src],self.counts[src])

def from_dense(keys,counts):
    r,s=np.nonzero(counts);v=counts[r,s];length=np.bincount(r,minlength=len(keys));dtype=np.uint16 if len(v)==0 or v.max()<=65535 else np.uint32
    return Table(np.asarray(keys,np.uint64),np.r_[0,np.cumsum(length,dtype=np.uint32)].astype(np.uint32),s.astype(np.uint8),v.astype(dtype))

def build_counts(train,max_order=12):
    ids=np.asarray(train,dtype=np.uint64)
    if ids.ndim!=1 or len(ids)<max_order+1 or max_order not in range(1,13) or np.any(ids>=V):raise ValueError('count domain')
    tables=[from_dense([0],np.bincount(ids.astype(int),minlength=V)[None,:])]
    keys=np.zeros(len(ids),np.uint64)
    for k in range(1,max_order+1):
        keys[k:]|=ids[:-k]<<np.uint64(5*(k-1));x=keys[k:];y=ids[k:]
        order=np.lexsort((y,x));x=x[order];y=y[order]
        starts=np.r_[0,np.flatnonzero((x[1:]!=x[:-1])|(y[1:]!=y[:-1]))+1]
        cnt=np.diff(np.r_[starts,len(x)]);xx=x[starts];yy=y[starts];rowstart=np.r_[0,np.flatnonzero(xx[1:]!=xx[:-1])+1]
        off=np.r_[rowstart,len(xx)].astype(np.uint32);dtype=np.uint16 if cnt.max()<=65535 else np.uint32
        tables.append(Table(xx[rowstart],off,yy.astype(np.uint8),cnt.astype(dtype)))
    return tuple(tables)

def budget_tables(tables,budget,mode='information'):
    if mode not in ('information','frequency') or budget<1024:raise ValueError('budget')
    base=sum(v.nbytes for v in tables[:2])+4*(len(tables)-2)
    if base>budget:raise ValueError('budget smaller than mandatory unigram/bigram')
    candidates=[];masks=[np.ones(len(t.keys),bool) if k<2 else np.zeros(len(t.keys),bool) for k,t in enumerate(tables)]
    for k,t in enumerate(tables[2:],2):
        counts=t.dense(t.keys);parent=tables[k-1].dense(t.keys&np.uint64((1<<(5*(k-1)))-1))
        n=counts.sum(1);distinct=np.count_nonzero(counts,axis=1);cost=12+distinct*(1+t.counts.itemsize)
        smooth=(parent+.5)/(parent.sum(1,keepdims=True)+.5*V)
        p=counts/np.maximum(n[:,None],1);info=(counts*np.log(np.maximum(p,1e-300)/smooth)).sum(1)
        if mode=='information':score=(info-.1*np.log1p(n)*(distinct-1))/cost
        else:score=n/cost
        for i,v in enumerate(score):
            # One-count rows often overfit; retain only if the information
            # criterion still values them, not by inspecting evaluation data.
            if v>0:candidates.append((float(v),int(n[i]),k,i,int(cost[i])))
    candidates.sort(reverse=True);used=base
    for _,_,k,i,c in candidates:
        if used+c<=budget:masks[k][i]=True;used+=c
    out=tuple(t.subset(m) for t,m in zip(tables,masks));assert sum(t.nbytes for t in out)<=budget
    return out

def context_counts(tables,tokens):
    tok=np.asarray(tokens,dtype=np.uint64)
    if tok.ndim!=2 or np.any(tok>=V):raise ValueError('token domain')
    b,t=tok.shape;out=np.zeros((b*t,len(tables),V),np.float64);out[:,0]=tables[0].dense(np.zeros(b*t,np.uint64))
    keys=np.zeros((b,t),np.uint64)
    for k,table in enumerate(tables[1:],1):
        if k>t:break
        keys[:,k-1:]|=tok[:,:t-k+1]<<np.uint64(5*(k-1))
        idx=np.arange(b*t).reshape(b,t)[:,k-1:].ravel();out[idx,k]=table.dense(keys[:,k-1:].ravel())
    return out

def hierarchical(counts,params,style):
    c=np.asarray(counts,float);p=(c[:,0]+.5)/(c[:,0].sum(1,keepdims=True)+.5*V)
    for k in range(1,c.shape[1]):
        z=c[:,k];n=z.sum(1,keepdims=True);distinct=np.count_nonzero(z,axis=1,keepdims=True);j=min(2,(k-1)//4)
        if style=='witten-bell':
            a=np.exp(params[j]);den=n+a*distinct
            p=np.where(n>0,(z+a*distinct*p)/np.maximum(den,1e-300),p)
        elif style=='discount':
            d=1/(1+np.exp(-params[j]));p=np.where(n>0,(np.maximum(z-d,0)+d*distinct*p)/np.maximum(n,1e-300),p)
        else:raise ValueError('smoothing')
    return p

def fit_memory(counts,labels,fit,select):
    y=np.asarray(labels,int);results=[]
    for style in ('witten-bell','discount'):
        def obj(v):
            p=hierarchical(counts[fit],v,style)
            return -np.log(np.maximum(p[np.arange(len(fit)),y[fit]],1e-300)).mean()+1e-4*np.sum(v*v)
        s=minimize(obj,np.zeros(3),method='L-BFGS-B',bounds=[(-5,5)]*3,options={'maxiter':35})
        p=hierarchical(counts[select],s.x,style);nll=float(-np.log(np.maximum(p[np.arange(len(select)),y[select]],1e-300)).mean());results.append((nll,style,s.x))
    best=min(results,key=lambda v:v[0]);return best[1],best[2],best[0]

def context_statistics(counts):
    n=counts.sum(2);order=np.max(np.where(n>0,np.arange(n.shape[1])[None,:],0),axis=1);highest=n[np.arange(len(n)),order]
    return np.stack((order/(n.shape[1]-1),np.log1p(highest),np.log1p(n[:,1]),np.log1p(n[:,min(3,n.shape[1]-1)])),axis=1)

def softmax(logits,temp=1.):
    v=np.asarray(logits,float)/temp;v-=v.max(1,keepdims=True);v=np.exp(v);return v/v.sum(1,keepdims=True)
def fit_temperature(logits,y,fit):
    from scipy.optimize import minimize_scalar
    f=lambda logt:float(-np.log(np.maximum(softmax(logits[fit],np.exp(logt))[np.arange(len(fit)),y[fit]],1e-300)).mean())
    r=minimize_scalar(f,bounds=(np.log(.5),np.log(2)),method='bounded',options={'xatol':1e-4});return float(np.exp(r.x))

def features(experts,stats):
    x=[stats]
    for p in experts:
        x.append(np.stack((-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1),p.max(1),np.sum(p*p,axis=1)),axis=1))
    for i,p in enumerate(experts):
        for q in experts[:i]:x.append(np.mean(abs(p-q),axis=1,keepdims=True))
    return np.concatenate(x,axis=1)

def gate_fit(experts,stats,y,fit,select):
    X=features(experts,stats);mu=X[fit].mean(0);sd=np.maximum(X[fit].std(0),1e-8);X=np.concatenate((np.ones((len(X),1)),(X-mu)/sd),axis=1)
    target=np.stack([p[np.arange(len(y)),y] for p in experts],axis=1);E=len(experts)
    candidates=[]
    for constant in (True,False):
        A=X[:,:1] if constant else X;d=A.shape[1]
        for reg in (1e-4,1e-3,1e-2):
            def obj(v):
                w=v.reshape(d,E-1);z=A[fit]@w;z=np.concatenate((z,np.zeros((len(z),1))),axis=1);gate=softmax(z);mix=np.sum(gate*target[fit],axis=1);loss=-np.log(np.maximum(mix,1e-300)).mean()+reg*np.sum(w[1:]**2);grad=gate*(1-target[fit]/np.maximum(mix[:,None],1e-300));g=A[fit].T@grad[:,:E-1]/len(fit);g[1:]+=2*reg*w[1:];return loss,g.ravel()
            opt=minimize(obj,np.zeros(d*(E-1)),jac=True,method='L-BFGS-B',bounds=[(-12,12)]*(d*(E-1)),options={'maxiter':100})
            w=opt.x.reshape(d,E-1);z=np.concatenate((A[select]@w,np.zeros((len(select),1))),axis=1);g=softmax(z);mix=(g*target[select]).sum(1);nll=float(-np.log(np.maximum(mix,1e-300)).mean())
            candidates.append((nll,constant,reg,w))
    best=min(candidates,key=lambda v:v[0]);const=min((v for v in candidates if v[1]),key=lambda v:v[0])
    def rec(v):return dict(selection_nll=v[0],constant=v[1],regularization=v[2],weights=v[3].tolist(),mean=mu.tolist(),scale=sd.tolist())
    return rec(best),rec(const)
def gate_predict(experts,stats,model):
    X=features(experts,stats);X=np.concatenate((np.ones((len(X),1)),(X-np.array(model['mean']))/np.array(model['scale'])),axis=1)
    if model['constant']:X=X[:,:1]
    z=np.concatenate((X@np.asarray(model['weights']),np.zeros((len(X),1))),axis=1);g=softmax(z);p=sum(g[:,i,None]*p for i,p in enumerate(experts));return p,g

@dataclass
class WeightedContextAutomaton:
    """Exact bounded weighted automaton; a state outputs occurrence counts via
    its labeled transitions. All equivalent continuation subgraphs are merged.
    """
    offsets:np.ndarray
    symbols:np.ndarray
    dest:np.ndarray
    occurrence:np.ndarray
    root:int
    max_order:int
    @property
    def nbytes(self):return sum(v.nbytes for v in (self.offsets,self.symbols,self.dest,self.occurrence))+16
    def transition(self,states,chars):
        states=np.asarray(states,int);chars=np.asarray(chars,np.uint8);result=np.full(states.shape,-1,int)
        valid=states>=0
        if not np.any(valid):return result
        ids=np.flatnonzero(valid.ravel());r=states.ravel()[ids];ch=chars.ravel()[ids]
        off=self.offsets[r].astype(np.int64);end=self.offsets[r+1].astype(np.int64)
        # Sorted symbols per state, vectorized search by CSR steps.
        for j in range(int(np.max(end-off,initial=0))):
            mask=off+j<end;z=np.flatnonzero(mask)
            eq=z[self.symbols[off[z]+j]==ch[z]]
            result.ravel()[ids[eq]]=self.dest[off[eq]+j]
        return result
    def dense(self,states):
        s=np.asarray(states,int).ravel();out=np.zeros((len(s),V),float);rows=np.flatnonzero(s>=0);st=s[rows]
        if len(rows):
            lengths=self.offsets[st+1]-self.offsets[st];prefix=np.r_[0,np.cumsum(lengths,dtype=np.int64)]
            ix=np.repeat(self.offsets[st],lengths)+np.arange(int(prefix[-1]))-np.repeat(prefix[:-1],lengths)
            rr=np.repeat(rows,lengths);out[rr,self.symbols[ix]]=self.occurrence[self.dest[ix]]
        return out
    def lookup_context_keys(self,keys,k):
        keys=np.asarray(keys,np.uint64);s=np.full(len(keys),self.root,int)
        for j in range(k-1,-1,-1):s=self.transition(s,((keys>>np.uint64(5*j))&np.uint64(31)).astype(np.uint8))
        return self.dense(s)
    def context_counts(self,tokens):
        tok=np.asarray(tokens,dtype=np.uint8);b,t=tok.shape;out=np.zeros((b*t,self.max_order+1,V),float);out[:,0]=self.dense(np.full(b*t,self.root,int))
        states=np.full((b,t),self.root,int)
        for k in range(1,min(t,self.max_order)+1):
            new=np.full((b,t),-1,int)
            if k==1:new=self.transition(states,tok)
            else:new[:,k-1:]=self.transition(states[:,k-2:-1],tok[:,k-1:])
            states=new;out[:,k]=self.dense(states)
        return out

def build_automaton(train,max_order=12,*,bounded=True):
    ids=np.asarray(train,int)
    if ids.ndim!=1 or len(ids)<max_order+1 or max_order not in range(1,13) or np.any((ids<0)|(ids>=V)):raise ValueError('automaton domain')
    # Suffix automaton: each state represents substrings with identical endpos
    # sets. Clone states carry zero direct occurrence; suffix-link summation
    # produces exact substring counts. Transition destination count is next
    # symbol frequency for the represented context.
    edges=[{}];link=[-1];length=[0];occ=[0];last=0
    for ch in ids:
        ch=int(ch);cur=len(edges);edges.append({});length.append(length[last]+1);link.append(0);occ.append(1);p=last
        while p>=0 and ch not in edges[p]:edges[p][ch]=cur;p=link[p]
        if p>=0:
            q=edges[p][ch]
            if length[p]+1==length[q]:link[cur]=q
            else:
                clone=len(edges);edges.append(dict(edges[q]));length.append(length[p]+1);link.append(link[q]);occ.append(0)
                while p>=0 and edges[p].get(ch)==q:edges[p][ch]=clone;p=link[p]
                link[q]=link[cur]=clone
        last=cur
    for v in sorted(range(1,len(edges)),key=length.__getitem__,reverse=True):occ[link[v]]+=occ[v]
    # The unbounded source SAM is not the final storage layout. Restrict to
    # contexts of <=max_order plus one target character, then minimize by
    # exact weighted continuation signature bottom-up. A depth-13 leaf only
    # needs its occurrence count, so equivalent leaves collapse.
    layers=[{0}]
    for k in range(max_order+1):layers.append({u for v in layers[-1] for u in edges[v].values()})
    signatures={};classes=[];prev={}
    for depth in reversed(range(len(layers))):
        cur={}
        for v in sorted(layers[depth]):
            sig=(0 if depth==0 else occ[v],() if depth==len(layers)-1 else tuple((ch,prev[u]) for ch,u in sorted(edges[v].items())))
            j=signatures.get(sig)
            if j is None:j=len(classes);signatures[sig]=j;classes.append(sig)
            cur[v]=j
        prev=cur
    root=prev[0]
    if not bounded:
        # Unbounded acyclic weighted minimization: no remaining-depth layers.
        signatures={};classes=[];prev={}
        for v in sorted(range(len(edges)),key=length.__getitem__,reverse=True):
            sig=(0 if v==0 else occ[v],tuple((ch,prev[u]) for ch,u in sorted(edges[v].items())))
            j=signatures.get(sig)
            if j is None:j=len(classes);signatures[sig]=j;classes.append(sig)
            prev[v]=j
        root=prev[0]
    offset=[0];symbols=[];dest=[];counts=[]
    for n,e in classes:
        counts.append(n)
        for ch,d in e:symbols.append(ch);dest.append(d)
        offset.append(len(dest))
    dtype=np.uint16 if len(classes)<=65535 else np.uint32;cdtype=np.uint16 if max(counts)<=65535 else np.uint32
    result=WeightedContextAutomaton(np.array(offset,np.uint32),np.array(symbols,np.uint8),np.array(dest,dtype),np.array(counts,cdtype),root,max_order)
    return result,{'sam_states':len(edges),'sam_transitions':sum(map(len,edges)),'reachable_layer_states':sum(map(len,layers)),'minimized_states':len(classes),'minimized_transitions':len(dest),'bytes':result.nbytes}

def pack24(values):
    v=np.asarray(values,np.uint32)
    if np.any(v>=1<<24):raise ValueError('24-bit storage cap')
    return np.stack((v&255,(v>>8)&255,(v>>16)&255),axis=1).astype(np.uint8)

@dataclass
class CompactContextAutomaton:
    offsets24:np.ndarray
    symbols:np.ndarray
    dest24:np.ndarray
    occurrence8:np.ndarray
    overflow_state:np.ndarray
    overflow_value:np.ndarray
    root:int
    max_order:int
    @property
    def nbytes(self):return sum(v.nbytes for v in (self.offsets24,self.symbols,self.dest24,self.occurrence8,self.overflow_state,self.overflow_value))+16
    @classmethod
    def from_automaton(cls,auto):
        occ=auto.occurrence;over=np.flatnonzero(occ>=255)
        return cls(pack24(auto.offsets),auto.symbols.copy(),pack24(auto.dest),np.minimum(occ,255).astype(np.uint8),over.astype(np.uint32),occ[over].astype(np.uint32),auto.root,auto.max_order)
    def save(self,path):
        np.savez_compressed(path,offsets24=self.offsets24,symbols=self.symbols,dest24=self.dest24,occurrence8=self.occurrence8,overflow_state=self.overflow_state,overflow_value=self.overflow_value,root=np.array(self.root),max_order=np.array(self.max_order))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            d=dict(a);d['root']=int(d['root']);d['max_order']=int(d['max_order']);return cls(**d)
    def unpack(self):
        def u(a):return a[:,0].astype(np.uint32)|(a[:,1].astype(np.uint32)<<8)|(a[:,2].astype(np.uint32)<<16)
        occ=self.occurrence8.astype(np.uint32);occ[self.overflow_state]=self.overflow_value
        return WeightedContextAutomaton(u(self.offsets24),self.symbols,u(self.dest24),occ,self.root,self.max_order)
    def context_counts(self,tokens,library=None):
        if library is None:return self.unpack().context_counts(tokens)
        import ctypes as C
        raw=np.asarray(tokens)
        if not np.issubdtype(raw.dtype,np.integer) or np.any((raw<0)|(raw>=V)):raise ValueError('token domain')
        tok=np.ascontiguousarray(raw,dtype=np.uint8)
        if tok.ndim!=2 or not 1<=tok.shape[0]<=4096 or not 1<=tok.shape[1]<=128 or np.any(tok>=V):raise ValueError('token domain')
        b,t=tok.shape;out=np.empty((b*t,self.max_order+1,V),np.uint16)
        lib=C.CDLL(str(library));fn=lib.axiom_context_counts;fn.restype=C.c_int
        fn.argtypes=[C.c_size_t,C.c_size_t,C.c_size_t,C.c_size_t,C.c_size_t,C.c_size_t,C.c_size_t]+[C.c_void_p]*8
        arr=(self.offsets24,self.symbols,self.dest24,self.occurrence8,self.overflow_state,self.overflow_value,tok,out)
        if fn(b,t,self.max_order,len(self.occurrence8),len(self.symbols),len(self.overflow_state),self.root,*(v.ctypes.data for v in arr)):raise RuntimeError('compact automaton rejected')
        return out

@dataclass
class ReverseFMContext:
    """Exact reverse-text FM index; preceding BWT characters are original next tokens.

    One rank checkpoint per 128 bytes, 16-bit exact counts. Context queries
    extend the interval by prepending the newest original token to the
    reversed previous suffix. Supports every context length up to the query
    bound, with no explicit per-context counts or suffix-array storage.
    """
    bwt:np.ndarray
    checkpoints:np.ndarray
    cumulative:np.ndarray
    block:int=128
    @property
    def nbytes(self):return self.bwt.nbytes+self.checkpoints.nbytes+self.cumulative.nbytes+8
    @classmethod
    def build(cls,train,block=128):
        raw=np.asarray(train,dtype=np.int64)
        if raw.ndim!=1 or not len(raw) or np.any((raw<0)|(raw>=V)) or block not in (64,128,256):raise ValueError('FM index domain')
        text=np.r_[raw[::-1]+1,0].astype(np.int32);n=len(text)
        # Exact prefix-doubling suffix array; only construction uses the SA.
        sa=np.arange(n,dtype=np.int32);rank=text.copy();step=1
        while step<n:
            tail=np.full(n,-1,dtype=np.int32);tail[:-step]=rank[step:]
            order=np.lexsort((tail,rank));r=rank[order];t=tail[order]
            change=np.r_[True,(r[1:]!=r[:-1])|(t[1:]!=t[:-1])]
            new=np.empty(n,np.int32);new[order]=np.cumsum(change,dtype=np.int32)-1;sa=order.astype(np.int32);rank=new
            if int(rank.max())==n-1:break
            step*=2
        bwt=text[(sa-1)%n].astype(np.uint8);total=np.bincount(bwt,minlength=V+1)
        if total.max()>65535:raise ValueError('16-bit rank checkpoint overflow')
        cumulative=np.r_[0,np.cumsum(total[:-1],dtype=np.uint32)].astype(np.uint32)
        rows=n//block+1;cp=np.zeros((rows,V+1),np.uint16)
        for i in range(1,rows):cp[i]=cp[i-1]+np.bincount(bwt[(i-1)*block:i*block],minlength=V+1).astype(np.uint16)
        return cls(bwt,cp,cumulative,block)
    def save(self,path):
        np.savez_compressed(path,bwt=self.bwt,checkpoints=self.checkpoints,cumulative=self.cumulative,block=np.array(self.block))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:return cls(a['bwt'],a['checkpoints'],a['cumulative'],int(a['block']))
    def rank(self,ch,pos):
        k=pos//self.block;return int(self.checkpoints[k,ch])+int(np.count_nonzero(self.bwt[k*self.block:pos]==ch))
    def interval(self,context):
        lo,hi=0,len(self.bwt)
        for ch in context:
            c=int(ch)+1;lo=int(self.cumulative[c])+self.rank(c,lo);hi=int(self.cumulative[c])+self.rank(c,hi)
        return lo,hi
    def counts_interval(self,lo,hi):
        a,b=lo//self.block,hi//self.block
        out=self.checkpoints[b].astype(np.int32)-self.checkpoints[a].astype(np.int32)
        out+=np.bincount(self.bwt[b*self.block:hi],minlength=V+1);out-=np.bincount(self.bwt[a*self.block:lo],minlength=V+1)
        return out[1:]
    def lookup_context_keys(self,keys,k):
        rows=[]
        for key in keys:
            context=[(int(key)>>(5*j))&31 for j in reversed(range(k))]
            rows.append(self.counts_interval(*self.interval(context)))
        return np.asarray(rows)
    def context_counts(self,tokens,max_order=12,library=None):
        raw=np.asarray(tokens)
        if raw.ndim!=2 or not np.issubdtype(raw.dtype,np.integer) or not 1<=raw.shape[0]<=4096 or not 1<=raw.shape[1]<=128 or np.any((raw<0)|(raw>=V)) or not 1<=max_order<=24:raise ValueError('token domain')
        tok=np.ascontiguousarray(raw,dtype=np.uint8);b,t=tok.shape
        if self.bwt.ndim!=1 or self.bwt.dtype!=np.uint8 or self.checkpoints.dtype!=np.uint16 or self.checkpoints.shape!=(len(self.bwt)//self.block+1,28) or self.cumulative.dtype!=np.uint32 or self.cumulative.shape!=(28,) or not all(v.flags.c_contiguous for v in (self.bwt,self.checkpoints,self.cumulative)):raise ValueError('FM array shape')
        if library is None:
            out=np.zeros((b*t,max_order+1,V),np.uint16)
            for i,row in enumerate(tok):
                for j in range(t):
                    for k in range(min(max_order,j+1)+1):out[i*t+j,k]=self.counts_interval(*self.interval(row[j-k+1:j+1] if k else ()))
            return out
        import ctypes as C
        out=np.empty((b*t,max_order+1,V),np.uint16)
        lib=C.CDLL(str(library));fn=lib.axiom_fm_context_counts;fn.restype=C.c_int
        fn.argtypes=[C.c_size_t]*6+[C.c_void_p]*5
        arr=(self.bwt,self.checkpoints,self.cumulative,tok,out)
        if fn(b,t,max_order,len(self.bwt),self.block,len(self.checkpoints),*(v.ctypes.data for v in arr)):raise RuntimeError('FM index rejected')
        return out

@dataclass
class BitplaneFMContext:
    """Five exact bitplanes per 64 symbols; rank by Boolean masks/popcount."""
    planes:np.ndarray
    checkpoints:np.ndarray
    cumulative:np.ndarray
    length:int
    block:int
    @property
    def nbytes(self):return self.planes.nbytes+self.checkpoints.nbytes+self.cumulative.nbytes+16
    @classmethod
    def from_reverse(cls,index,block=512):
        if block not in (128,256,512,1024):raise ValueError('bitplane checkpoint stride')
        bwt=index.bwt;n=len(bwt);groups=(n+63)//64;v=np.zeros(groups*64,np.uint8);v[:n]=bwt;v=v.reshape(groups,64)
        shifts=np.left_shift(np.uint64(1),np.arange(64,dtype=np.uint64))
        planes=np.stack([((v>>j&1).astype(np.uint64)*shifts).sum(1,dtype=np.uint64) for j in range(5)],axis=1)
        cp=np.zeros((n//block+1,28),np.uint16)
        for i in range(1,len(cp)):cp[i]=cp[i-1]+np.bincount(bwt[(i-1)*block:i*block],minlength=28).astype(np.uint16)
        return cls(np.ascontiguousarray(planes),cp,index.cumulative.copy(),n,block)
    def save(self,path):
        np.savez_compressed(path,planes=self.planes,checkpoints=self.checkpoints,cumulative=self.cumulative,length=np.array(self.length),block=np.array(self.block))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:return cls(a['planes'],a['checkpoints'],a['cumulative'],int(a['length']),int(a['block']))
    def context_counts(self,tokens,max_order=12,library=None):
        raw=np.asarray(tokens)
        if raw.ndim!=2 or not np.issubdtype(raw.dtype,np.integer) or not 1<=raw.shape[0]<=4096 or not 1<=raw.shape[1]<=128 or np.any((raw<0)|(raw>=V)) or not 1<=max_order<=24:raise ValueError('token domain')
        if self.planes.dtype!=np.uint64 or self.planes.shape!=((self.length+63)//64,5) or self.checkpoints.dtype!=np.uint16 or self.checkpoints.shape!=(self.length//self.block+1,28) or self.cumulative.dtype!=np.uint32 or self.cumulative.shape!=(28,) or not all(v.flags.c_contiguous for v in (self.planes,self.checkpoints,self.cumulative)):raise ValueError('bitplane shape')
        if library is None:
            v=np.zeros(((self.length+63)//64,64),np.uint8)
            for i in range(5):v|=(((self.planes[:,i,None]>>np.arange(64,dtype=np.uint64))&1)<<i).astype(np.uint8)
            index=ReverseFMContext(v.ravel()[:self.length],self.checkpoints,self.cumulative,self.block)
            return index.context_counts(raw,max_order)
        import ctypes as C
        tok=np.ascontiguousarray(raw,dtype=np.uint8);b,t=tok.shape;out=np.empty((b*t,max_order+1,V),np.uint16);lib=C.CDLL(str(library));fn=lib.axiom_bitplane_context_counts;fn.restype=C.c_int;fn.argtypes=[C.c_size_t]*6+[C.c_void_p]*5
        arr=(self.planes,self.checkpoints,self.cumulative,tok,out)
        if fn(b,t,max_order,self.length,self.block,len(self.checkpoints),*(v.ctypes.data for v in arr)):raise RuntimeError('bitplane FM index rejected')
        return out

def bitplane_query_keys(index,keys,k,library):
    import ctypes as C
    keys=np.ascontiguousarray(keys,dtype=np.uint64)
    if keys.ndim!=1 or not 1<=len(keys)<=1000000 or not 0<=k<=12 or np.any(keys>=np.uint64(1<<(5*k))):raise ValueError('context key domain')
    if index.planes.dtype!=np.uint64 or index.planes.shape!=((index.length+63)//64,5) or index.checkpoints.dtype!=np.uint16 or index.checkpoints.shape!=(index.length//index.block+1,28) or index.cumulative.dtype!=np.uint32 or index.cumulative.shape!=(28,):raise ValueError('bitplane shape')
    out=np.empty((len(keys),V),np.uint16);lib=C.CDLL(str(library));fn=lib.axiom_bitplane_query_keys;fn.restype=C.c_int;fn.argtypes=[C.c_size_t]*5+[C.c_void_p]*5
    if fn(len(keys),k,index.length,index.block,len(index.checkpoints),*(v.ctypes.data for v in (index.planes,index.checkpoints,index.cumulative,keys,out))):raise RuntimeError('FM query rejected')
    return out

class CalibratedContextEnsemble:
    """Runnable exact-memory inference for a set of already loaded experts.

    Experts expose forward(tokens) -> logits; returned probabilities use the
    original 27-character vocabulary. No model or gate is trained here.
    """
    def __init__(self,experts,temperatures,index,style,params,gate,library=None,max_order=12):
        if not experts or len(experts)!=len(temperatures):raise ValueError('expert contract')
        self.experts=tuple(experts);self.temperatures=tuple(temperatures);self.index=index;self.style=style;self.params=params;self.gate=gate;self.library=library;self.max_order=max_order
    def predict_proba(self,tokens):
        x=np.asarray(tokens)
        if x.ndim!=2 or not np.issubdtype(x.dtype,np.integer) or not 1<=x.shape[1]<=24 or np.any((x<0)|(x>=V)):raise ValueError('model context domain')
        neural=[softmax(m.forward(x).reshape(-1,V),t) for m,t in zip(self.experts,self.temperatures)]
        counts=self.index.context_counts(x,self.max_order,self.library);memory=hierarchical(counts,self.params,self.style);p,w=gate_predict(neural+[memory],context_statistics(counts),self.gate)
        return p.reshape(*x.shape,V)
