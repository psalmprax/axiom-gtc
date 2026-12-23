"""Independent exact-integer fixture evidence and representation selection."""
import json,statistics,time
import numpy as np
from axiom_gtc.structure_portfolio import discover,verify

def main():
    rng=np.random.default_rng(2026);n=64;i,j=np.indices((n,n))
    weights={
      'butterfly':np.array([[(-1)**((a&b).bit_count()) for b in range(n)] for a in range(n)],np.int8),
      'toeplitz':rng.integers(-4,5,2*n-1,dtype=np.int8)[i-j+n-1],
      'circulant':rng.integers(-4,5,n,dtype=np.int8)[(i-j)%n],
      'kronecker':np.kron(rng.integers(-2,3,(8,8),dtype=np.int8),rng.integers(-2,3,(8,8),dtype=np.int8)),
      'rank3':(rng.integers(-2,3,(n,3),dtype=np.int16)@rng.integers(-2,3,(3,n),dtype=np.int16)).astype(np.int8),
      'random':rng.integers(-7,8,(n,n),dtype=np.int8)}
    for name,w in weights.items():
        a,b=(rng.integers(-128,128,(32,n),dtype=np.int16) for _ in range(2))
        t=time.perf_counter_ns();p=discover(w,depth=1);setup=time.perf_counter_ns()-t
        if not verify(p,w):raise RuntimeError('independent coefficient rejection')
        dense=w.astype(np.int64)
        oracle=lambda x:np.asarray(x.astype(object)@w.astype(object).T,dtype=np.int64)
        routes={'dense':lambda x:x.astype(np.int64)@dense.T,'structure':p.apply}
        if p.kind in ('toeplitz','circulant'):routes['ntt']=lambda x:p.apply(x,convolution='ntt')
        for fn in routes.values():
            np.testing.assert_array_equal(fn(a),oracle(a))
            for _ in range(3):fn(a)
        times={k:[] for k in routes}
        for k in range(31):
            for name0 in tuple(routes) if k%2==0 else tuple(reversed(routes)):
                t=time.perf_counter_ns();routes[name0](a);times[name0].append(time.perf_counter_ns()-t)
        med={k:statistics.median(v) for k,v in times.items()};selected=min(med,key=med.get)
        y=oracle(b)
        for fn in routes.values():np.testing.assert_array_equal(fn(b),y)
        ts=[]
        for _ in range(31):
            t=time.perf_counter_ns();routes[selected](b);ts.append(time.perf_counter_ns()-t)
        print(json.dumps(dict(kind='structure_evidence',fixture=name,route=p.kind,shape=[32,n,n],source_int8_bytes=w.nbytes,structured_logical_bytes=p.bytes,dense_execution_weight_bytes=dense.nbytes,discovery_ns=setup,calibration_median_ns=med,selected=selected,heldout_median_ns=statistics.median(ts),heldout_exact=True,energy_joules=None)),flush=True)
if __name__=='__main__':main()
