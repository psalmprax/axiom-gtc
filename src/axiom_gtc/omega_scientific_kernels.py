"""CPU scientific-kernel comparison, structure and conversion costs included."""
import time
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

def timeit(f,repeat=9):
    f();xs=[]
    for _ in range(repeat):
        t=time.perf_counter();f();xs.append(time.perf_counter()-t)
    return float(np.median(xs))

def actual_binary(models,seed=4813):
    models=list(models)
    for r in models:
        m=r["model"];n=m["degree"];t=np.asarray(m["tensor"])
        if type(n) is not int or n not in (12,24) or t.shape!=(n,n) or t.dtype.kind not in "iu" or np.any(t<0) or np.any(t>=2**n):raise ValueError("invalid field tensor")
    rng=np.random.default_rng(seed);result=[]
    for n in (12,24):
        ms=[r["model"]["tensor"] for r in models if r["model"]["degree"]==n]
        if not ms:continue
        T=np.asarray(ms,dtype=np.uint32)
        # A fixed output bit gives a real binary bilinear form per source region.
        A=(T&1).astype(np.uint8)
        x=rng.integers(0,2,(len(ms),256,n),dtype=np.uint8)
        def pack():return np.sum(A.astype(np.uint32)<<np.arange(n,dtype=np.uint32),axis=2,dtype=np.uint32)
        def pack_input():return np.sum(x.astype(np.uint32)<<np.arange(n,dtype=np.uint32),axis=2,dtype=np.uint32)
        P=pack();X=pack_input()
        def dense():return np.einsum("mij,mbj->mbi",A,x,dtype=np.uint8,optimize=True)&1
        def packed():return np.bitwise_count(P[:,None,:]&X[:,:,None])&1
        if not np.array_equal(dense(),packed()):raise ValueError("binary mismatch")
        with threadpool_limits(limits=1):
            t0=timeit(dense);t1=timeit(packed);tc=timeit(pack);ti=timeit(pack_input)
        result.append({"degree":n,"actual_matrices":len(ms),"batch":256,"dense_seconds":t0,"packed_seconds":t1,"matrix_packing_seconds":tc,"input_packing_seconds":ti,
                      "dense_storage_bytes":A.nbytes+x.nbytes,"packed_storage_bytes":P.nbytes+X.nbytes,"outputs":len(ms)*256*n})
    return result

def block_sparse(seed=4813):
    rng=np.random.default_rng(seed);out=[]
    for density in (.025,.15,.65):
        n=1024;b=16;nb=n//b
        A=np.zeros((n,n));mask=rng.random((nb,nb))<density
        for i,j in zip(*np.where(mask)):A[i*b:(i+1)*b,j*b:(j+1)*b]=rng.normal(size=(b,b))
        X=rng.normal(size=(n,16))
        with threadpool_limits(limits=1):
            csr=sparse.csr_matrix(A);bsr=sparse.bsr_matrix(A,blocksize=(b,b))
            want=A@X
            if not np.allclose(csr@X,want) or not np.allclose(bsr@X,want):raise ValueError("sparse mismatch")
            td=timeit(lambda:A@X);tc=timeit(lambda:csr@X);tb=timeit(lambda:bsr@X)
            cc=timeit(lambda:sparse.csr_matrix(A),5);bc=timeit(lambda:sparse.bsr_matrix(A,blocksize=(b,b)),5)
        def bytes_(m):return m.data.nbytes+m.indices.nbytes+m.indptr.nbytes
        out.append({"block_density":float(mask.mean()),"dense_seconds":td,"csr_seconds":tc,"bsr_seconds":tb,"csr_conversion_seconds":cc,"bsr_conversion_seconds":bc,"dense_bytes":A.nbytes,"csr_bytes":bytes_(csr),"bsr_bytes":bytes_(bsr)})
    return out

def stencil(seed=0):
    rng=np.random.default_rng(seed);n=192;x=rng.normal(size=(n,n));N=n*n
    # periodic 5-point stencil
    idx=np.arange(N).reshape(n,n);row=np.tile(idx.ravel(),5)
    col=np.concatenate([idx.ravel(),np.roll(idx,1,0).ravel(),np.roll(idx,-1,0).ravel(),np.roll(idx,1,1).ravel(),np.roll(idx,-1,1).ravel()])
    data=np.repeat([.6,.1,.1,.1,.1],N);A=sparse.csr_matrix((data,(row,col)),shape=(N,N))
    def csr():return (A@x.ravel()).reshape(n,n)
    def fused():return .6*x+.1*(np.roll(x,1,0)+np.roll(x,-1,0)+np.roll(x,1,1)+np.roll(x,-1,1))
    if not np.allclose(csr(),fused()):raise ValueError("stencil")
    return {"grid":n,"csr_seconds":timeit(csr),"matrix_free_seconds":timeit(fused),"csr_operator_bytes":A.data.nbytes+A.indices.nbytes+A.indptr.nbytes,"matrix_free_operator_bytes":0}

def algebraic_elimination(seed=0):
    # x + .2y = f; .3x + y = g, fixed two-variable linear DAE algebraic stage.
    rng=np.random.default_rng(seed);fg=rng.normal(size=(50000,2));A=np.array([[1.,.2],[.3,1.]])
    def direct():return np.linalg.solve(A,fg.T).T
    def reduced():
        x=(fg[:,0]-.2*fg[:,1])/.94
        return np.column_stack([x,fg[:,1]-.3*x])
    a,b=direct(),reduced()
    if not np.allclose(a,b):raise ValueError("elimination")
    with threadpool_limits(limits=1):t0=timeit(direct);t1=timeit(reduced)
    return {"samples":len(fg),"direct_seconds":t0,"eliminated_seconds":t1,"max_residual":float(np.max(np.abs(b@A.T-fg)))}
