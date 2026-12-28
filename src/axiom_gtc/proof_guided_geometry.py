"""Conservative exact-structure simulation of exchangeable finite-level sites.

The represented Hilbert subspace is the tensor product of normalized symmetric
occupation spaces for a partition of sites. Floating-point amplitudes are not
claimed to be exact; structural refinement is lossless by the multinomial identity.
Only explicitly admitted collective one-site unitaries and occupation-diagonal
phases are supported. No merging, truncation or arbitrary-unitary claim.
"""
from functools import lru_cache
import hashlib
from math import comb, factorial
from numbers import Integral, Real
import numpy as np


@lru_cache(maxsize=256)
def occupations(n, d):
    if d == 1:
        return ((n,),)
    return tuple((k,) + tail for k in range(n, -1, -1)
                 for tail in occupations(n-k, d-1))


def occupation_dimension(n, d):
    return comb(n+d-1, d-1)


def _multiplicity(a):
    result = factorial(sum(a))
    for k in a:
        result //= factorial(k)
    return result


def symmetric_power(u, n, max_matrix_entries=2_000_000):
    """Normalized Sym^n(U) via the creation/annihilation recurrence."""
    u = np.asarray(u, dtype=np.complex128)
    if u.ndim != 2 or u.shape[0] != u.shape[1] or u.shape[0] < 2:
        raise ValueError("invalid local matrix")
    d = u.shape[0]
    if not np.all(np.isfinite(u)) or not np.allclose(u.conj().T @ u, np.eye(d), rtol=0, atol=1e-12):
        raise ValueError("nonunitary local matrix")
    if not isinstance(n,Integral) or n < 0 or occupation_dimension(n,d)**2 > max_matrix_entries:
        raise MemoryError("symmetric-power matrix budget")
    prev = np.ones((1,1), dtype=np.complex128)
    for k in range(1,n+1):
        a = np.asarray(occupations(k,d))
        lookup = {v:i for i,v in enumerate(occupations(k-1,d))}
        indices, factors = [], []
        for j in range(d):
            ix = np.flatnonzero(a[:,j])
            reduced = a[ix].copy()
            reduced[:,j] -= 1
            indices.append((ix,np.array([lookup[tuple(v)] for v in reduced])))
            factors.append(np.sqrt(a[ix,j]/k))
        out = np.zeros((len(a),len(a)), dtype=np.complex128)
        for i in range(d):
            ai,bi = indices[i]
            for j in range(d):
                aj,bj = indices[j]
                out[np.ix_(ai,aj)] += u[i,j]*factors[i][:,None]*factors[j][None,:]*prev[np.ix_(bi,bj)]
        prev = out
    return prev


def symmetric_generator(u,n,max_entries=2_000_000):
    """Sparse second-quantized logarithm, structurally exact, numerical exp action."""
    from scipy.linalg import schur
    from scipy.sparse import coo_matrix
    u=np.asarray(u,dtype=np.complex128)
    if u.ndim!=2 or u.shape[0]!=u.shape[1] or u.shape[0]<2 or not isinstance(n,Integral) or n<0:
        raise ValueError("invalid generator inputs")
    d=len(u)
    if not np.all(np.isfinite(u)) or not np.allclose(u.conj().T@u,np.eye(d),rtol=0,atol=1e-12):
        raise ValueError("nonunitary local matrix")
    if occupation_dimension(n,d)*d*d>max_entries:
        raise MemoryError("sparse generator budget")
    t,v=schur(u,output="complex")
    angles=np.angle(np.diag(t))
    reconstruct=(v*np.exp(1j*angles))@v.conj().T
    if np.max(abs(reconstruct-u))>1e-12:
        raise ArithmeticError("local logarithm reconstruction")
    h=(v*angles)@v.conj().T
    h=(h+h.conj().T)/2
    occ=occupations(n,d); lookup={a:i for i,a in enumerate(occ)}
    rows=[];cols=[];vals=[]
    for col,a in enumerate(occ):
        for j,k in enumerate(a):
            if k==0: continue
            for i in range(d):
                if i==j:
                    rows.append(col); cols.append(col); vals.append(h[i,j]*k)
                else:
                    b=list(a);b[j]-=1;b[i]+=1
                    rows.append(lookup[tuple(b)]);cols.append(col)
                    vals.append(h[i,j]*np.sqrt(k*(a[i]+1)))
    g=coo_matrix((np.array(vals,dtype=np.complex128),(rows,cols)),shape=(len(occ),len(occ))).tocsr()
    g.eliminate_zeros()
    return g


class ProofGeometry:
    """Refine the site partition only when a supported instruction requires it."""
    def __init__(self,n,d=2,*,max_entries=2_000_000,max_matrix_entries=2_000_000,backend="recurrence"):
        if backend not in ("recurrence","generator","auto"): raise ValueError("unknown backend")
        self.backend=backend
        if not isinstance(n,Integral) or not isinstance(d,Integral) or n<1 or d<2:
            raise ValueError("positive site count and at least two local levels required")
        self.n,self.d=int(n),int(d)
        self.max_entries=int(max_entries)
        self.max_matrix_entries=int(max_matrix_entries)
        dim=occupation_dimension(n,d)
        if dim>max_entries: raise MemoryError("initial state budget")
        self.groups=[tuple(range(n))]
        self.state=np.zeros(dim,np.complex128)
        self.state[0]=1
        self.trace=[dim]
        self.splits=[]
        self.split_certificates=[]
        self._matrix_cache={}
        self.max_gate_matrix_entries=0
        self.max_gate_storage_bytes=0
        self.route_trace=[]

    def _sites(self,sites):
        a=tuple(sites)
        if not a or any(not isinstance(i,Integral) or not 0<=i<self.n for i in a) or len(set(a))!=len(a):
            raise ValueError("invalid site subset")
        return set(a)

    def refine(self,sites):
        """Preflight the whole refinement before performing any mutation."""
        selected=self._sites(sites)
        plan=[]
        total=1
        for g in self.groups:
            left=tuple(x for x in g if x in selected)
            right=tuple(x for x in g if x not in selected)
            plan.append((g,left,right))
            total*=occupation_dimension(len(left),self.d)*occupation_dimension(len(right),self.d)
        if total>self.max_entries: raise MemoryError("refined state budget")
        for g,left,right in plan:
            if not left or not right: continue
            axis=self.groups.index(g)
            a,b=occupations(len(left),self.d),occupations(len(right),self.d)
            lookup={v:i for i,v in enumerate(occupations(len(g),self.d))}
            index=np.empty((len(a),len(b)),np.intp); scale=np.empty(index.shape)
            denom=comb(len(g),len(left)); totals=[0]*len(lookup); digest=hashlib.sha256()
            for i,v in enumerate(a):
                for j,w in enumerate(b):
                    z=tuple(x+y for x,y in zip(v,w))
                    index[i,j]=lookup[z]
                    # Two independent combinatorial expressions for the same square:
                    # C(n_L,v) C(n_R,w) / C(n,z) = prod_j C(z_j,v_j) / C(n,n_L).
                    numerator=1
                    for zj,vj in zip(z,v): numerator*=comb(zj,vj)
                    if numerator*_multiplicity(z)!=denom*_multiplicity(v)*_multiplicity(w):
                        raise ArithmeticError("split coefficient certificate")
                    totals[lookup[z]]+=numerator
                    digest.update(f"{i},{j},{lookup[z]},{numerator},{denom};".encode())
                    scale[i,j]=np.sqrt(numerator/denom)
            if any(total!=denom for total in totals):
                raise ArithmeticError("split isometry certificate")
            self.split_certificates.append(dict(parent=list(g),left=list(left),right=list(right),
                    local_dimension=self.d,columns=len(lookup),entries=index.size,denominator=denom,
                    sha256=digest.hexdigest()))
            expanded=np.take(self.state,index,axis=axis)
            shape=(1,)*axis+scale.shape+(1,)*(self.state.ndim-axis-1)
            self.state=expanded*scale.reshape(shape)
            self.groups[axis:axis+1]=[left,right]
            self.splits.append((g,left,right))
        return selected

    def _route(self,k):
        dim=occupation_dimension(k,self.d)
        if self.backend!="auto":return self.backend
        # Conservative storage count for an unweighted d^2-per-column sparse generator.
        rec=dim*dim;gen=dim*self.d**2
        if rec>self.max_matrix_entries and gen<=self.max_matrix_entries:return "generator"
        if gen>self.max_matrix_entries and rec<=self.max_matrix_entries:return "recurrence"
        return "generator" if 20*gen+4*(dim+1)<16*rec else "recurrence"

    def collective(self,sites,u):
        selected=self._sites(sites)
        u=np.asarray(u,dtype=np.complex128)
        if u.shape!=(self.d,self.d) or not np.all(np.isfinite(u)) or not np.allclose(u.conj().T@u,np.eye(self.d),rtol=0,atol=1e-12):
            raise ValueError("invalid/nonunitary local gate")
        # Reject resource overflow before structural mutation.
        for g in self.groups:
            k=len(selected.intersection(g))
            if k and (occupation_dimension(k,self.d)**2 if self._route(k)=="recurrence" else occupation_dimension(k,self.d)*self.d**2)>self.max_matrix_entries:
                raise MemoryError("symmetric-power matrix budget")
        self.refine(selected)
        for axis,g in enumerate(self.groups):
            if not set(g)<=selected: continue
            k=len(g); route=self._route(k); key=(k,route,u.tobytes()); self.route_trace.append((k,route))
            if key not in self._matrix_cache:
                self._matrix_cache[key]=(symmetric_power(u,k,self.max_matrix_entries) if route=="recurrence" else symmetric_generator(u,k,self.max_matrix_entries))
                # Reuse only within this instruction; no unbounded persistent cache.
            mat=self._matrix_cache[key]
            if route=="recurrence":
                self.max_gate_storage_bytes=max(self.max_gate_storage_bytes,mat.nbytes)
                self.max_gate_matrix_entries=max(self.max_gate_matrix_entries,mat.size)
                self.state=np.moveaxis(np.tensordot(mat,self.state,axes=(1,axis)),0,axis)
            else:
                from scipy.sparse.linalg import expm_multiply
                self.max_gate_matrix_entries=max(self.max_gate_matrix_entries,mat.nnz)
                self.max_gate_storage_bytes=max(self.max_gate_storage_bytes,mat.data.nbytes+mat.indices.nbytes+mat.indptr.nbytes)
                front=np.moveaxis(self.state,axis,0)
                data=expm_multiply(1j*mat,front.reshape(front.shape[0],-1),traceA=1j*mat.diagonal().sum())
                self.state=np.moveaxis(data.reshape(front.shape),0,axis)
        self._matrix_cache.clear()
        self.trace.append(self.state.size)

    def phase(self,sites,level,linear,quadratic):
        selected=self._sites(sites)
        if not isinstance(level,Integral) or not 0<=level<self.d or not isinstance(linear,Real) or not isinstance(quadratic,Real) or not np.isfinite(linear) or not np.isfinite(quadratic):
            raise ValueError("invalid occupation phase")
        if not np.isfinite(abs(float(linear))*self.n+abs(float(quadratic))*self.n*(self.n-1)/2):
            raise ValueError("occupation phase overflow")
        self.refine(selected)
        k=0
        for i,g in enumerate(self.groups):
            if set(g)<=selected:
                counts=np.array([v[level] for v in occupations(len(g),self.d)])
                k=k+counts.reshape((1,)*i+(len(counts),)+(1,)*(len(self.groups)-i-1))
        self.state*=np.exp(1j*(linear*k+quadratic*k*(k-1)/2))
        self.trace.append(self.state.size)

    def apply(self,op):
        if op[0]=="collective": self.collective(*op[1:])
        elif op[0]=="phase": self.phase(*op[1:])
        else: raise ValueError("unsupported operation: no invariant certificate")

    def amplitudes(self, max_dense=100_000):
        """Diagnostic dense lift, not a simulator route for wide states."""
        if self.d**self.n>max_dense: raise MemoryError("dense diagnostic budget")
        shape=(self.d,)*self.n
        result=np.empty(shape,np.complex128)
        maps=[{v:i for i,v in enumerate(occupations(len(g),self.d))} for g in self.groups]
        for x in np.ndindex(shape):
            counts=[tuple(sum(x[s]==j for s in g) for j in range(self.d)) for g in self.groups]
            ix=tuple(m[v] for m,v in zip(maps,counts))
            mult=np.prod([_multiplicity(v) for v in counts],dtype=np.float64)
            result[x]=self.state[ix]/np.sqrt(mult)
        return result

    def canonical(self):
        order=sorted(range(len(self.groups)),key=lambda i:self.groups[i])
        return tuple(self.groups[i] for i in order),np.transpose(self.state,order)


def verify_split_certificate(cert):
    """Independent integer verification of a split's combinatorial certificate.

    This proves the claimed coefficient map is an isometry, not that arbitrary
    floating-point amplitudes or subsequent library calls are error-free.
    """
    try:
        g,l,r=map(tuple,(cert["parent"],cert["left"],cert["right"]))
        d=cert["local_dimension"]
        if not isinstance(d,Integral) or d<2 or not l or not r or len(set(g))!=len(g) or set(l)&set(r) or set(g)!=set(l)|set(r):
            return False
        if tuple(x for x in g if x in set(l))!=l or tuple(x for x in g if x in set(r))!=r:
            return False
        a,b,z=occupations(len(l),d),occupations(len(r),d),occupations(len(g),d)
        lookup={v:i for i,v in enumerate(z)}
        denominator=comb(len(g),len(l))
        sums=[0]*len(z);digest=hashlib.sha256()
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                parent=tuple(v+w for v,w in zip(x,y));k=lookup[parent]
                # Independent factorial ratio, rather than a product of binomial terms.
                num=(denominator*_multiplicity(x)*_multiplicity(y))
                divisor=_multiplicity(parent)
                if num%divisor:return False
                num//=divisor;sums[k]+=num
                digest.update(f"{i},{j},{k},{num},{denominator};".encode())
        return (all(s==denominator for s in sums) and cert["columns"]==len(z) and cert["entries"]==len(a)*len(b)
                and cert["denominator"]==denominator and cert["sha256"]==digest.hexdigest())
    except (KeyError,ValueError,TypeError,OverflowError):
        return False
