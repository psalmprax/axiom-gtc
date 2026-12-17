"""Optional matched CPU convolution pilot. Requires numpy, scipy, torch."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, scipy, scipy.signal as s,torch,time,statistics,csv,sys,random
from axiom_gtc.neural_arithmetic import sparse_conv1d
torch.set_num_threads(1);r=np.random.default_rng(631);rr=random.Random(631)
for i in range(100):
    n=int(r.integers(1,80));m=int(r.integers(1,40))
    a=r.integers(-127,128,n,dtype=np.int64);b=r.integers(-127,128,m,dtype=np.int64);b[r.random(m)<.7]=0
    assert np.array_equal(sparse_conv1d(a,b),np.convolve(a,b))
print('100 oracle checks; numpy',np.__version__,'scipy',scipy.__version__,'torch',torch.__version__,file=sys.stderr)
wr=csv.writer(sys.stdout);wr.writerow(['signal','kernel','taps','numpy_us','scipy_direct_us','scipy_fft_rounded_us','torch_float64_us','sparse_us','vs_scipy_direct','vs_fastest_baseline'])
for n,m,k in ((4096,31,3),(4096,255,8),(16384,255,8),(16384,1023,16),(65536,1023,16),(4096,255,255)):
    a=r.integers(-127,128,n,dtype=np.int64);b=np.zeros(m,dtype=np.int64)
    ix=r.choice(m,k,replace=False);b[ix]=r.choice([-7,-3,1,3,7],k)
    expected=np.convolve(a,b)
    def pt_float():
        x=torch.from_numpy(a).to(torch.float64).reshape(1,1,-1)
        w=torch.from_numpy(b[::-1].copy()).to(torch.float64).reshape(1,1,-1)
        return torch.nn.functional.conv1d(x,w,padding=m-1).reshape(-1).numpy()
    assert np.array_equal(pt_float(),expected)
    fs=[lambda:np.convolve(a,b),lambda:s.convolve(a,b,method='direct'),
        lambda:np.rint(s.fftconvolve(a,b)).astype(np.int64),
        lambda:pt_float().astype(np.int64),lambda:sparse_conv1d(a,b)]
    for f in fs:assert np.array_equal(f(),expected)
    samples=[[] for _ in fs]
    for _ in range(7):
        order=list(range(5));rr.shuffle(order)
        for i in order:
            t=time.perf_counter_ns();z=fs[i]();samples[i].append((time.perf_counter_ns()-t)/1000)
            assert np.array_equal(z,expected)
    v=[statistics.median(x) for x in samples]
    wr.writerow([n,m,k,*[round(x,3) for x in v],round(v[1]/v[4],3),round(min(v[:4])/v[4],3)]);sys.stdout.flush()
