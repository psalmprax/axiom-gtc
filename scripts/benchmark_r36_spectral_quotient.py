import argparse,json,math,random,time,statistics,itertools
from pathlib import Path
import numpy as np
from axiom_gtc.r36_spectral_quotient import SpectralQuotient

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args();small=[];wide=[]
    for i,seed in enumerate(range(36400,36424)):
        m=(2,3,4,6)[i%4];n=2+(i//4)%2;rng=np.random.default_rng(seed)
        modes=rng.integers(0,m,(4,n));modes[-1]=modes[0];weights=np.array([1,2,-3,-1])
        f=SpectralQuotient(m,n,modes,weights);inputs=np.array(list(itertools.product(range(m),repeat=n)),np.int64)
        direct,_=f.evaluate_direct(inputs);compressed,_=f.evaluate_quotient(inputs)
        assert np.array_equal(direct,compressed)
        # Test all translation shifts using the full, independent dense values.
        table=direct.reshape((m,)*n+(direct.shape[-1],));true=[]
        for k in inputs:
            if np.array_equal(table,np.roll(table,tuple(k),axis=tuple(range(n)))):true.append(k)
        assert len(true)==f.period_count and all(f.chart.annihilates(k) for k in true)
        small.append(dict(seed=seed,n=n,m=m,periods=len(true),quotient_count=f.quotient_count,terms=len(f.weights),exact=True))
    for i,seed in enumerate(range(36500,36508)):
        m=(2,3,4,6,12,18,30,36)[i];n=64 if i%2==0 else 128;rng=np.random.default_rng(seed)
        basis=rng.integers(0,m,(8,n),dtype=np.int64);modes=rng.integers(0,m,(96,8))@basis%m;weights=rng.integers(-7,8,96);t=time.perf_counter();f=SpectralQuotient(m,n,modes,weights);compile_sec=time.perf_counter()-t
        rr=random.Random(seed);base=rng.integers(0,m,(64,n));period=np.array([f.chart.sample_character(rr) for _ in range(4096)])
        batch={"repeated":(base[np.arange(4096)%64]+period)%m,"iid":rng.integers(0,m,(4096,n))}
        results={}
        for name,x in batch.items():
            direct_times=[];quot_times=[]
            for _ in range(3):
                t=time.perf_counter();y,ud=f.evaluate_direct(x);direct_times.append(time.perf_counter()-t)
                t=time.perf_counter();z,uq=f.evaluate_quotient(x);quot_times.append(time.perf_counter()-t)
                assert np.array_equal(y,z) and ud==uq
            results[name]=dict(unique=uq,direct_seconds=direct_times,quotient_seconds=quot_times,
                               speedup=statistics.median(direct_times)/statistics.median(quot_times))
        wide.append(dict(n=n,m=m,seed=seed,terms=len(f.weights),period_count=f.period_count,quotient_count=f.quotient_count,
                         quotient_coordinates=f.quotient_coordinates,compile_seconds=compile_sec,results=results))
        print(seed,n,m,len(f.weights),f.quotient_coordinates,[(k,v['speedup']) for k,v in results.items()],flush=True)
    a.out.write_text(json.dumps(dict(small=small,wide=wide,scope="explicit sparse Fourier functions, exact group translation quotient"),indent=2)+"\n")
if __name__=="__main__":main()
