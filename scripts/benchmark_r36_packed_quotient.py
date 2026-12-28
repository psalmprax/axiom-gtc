"""Fresh and original panel comparison of packed exact quotient addresses."""
import argparse,json,random,time,statistics
from pathlib import Path
import numpy as np
from axiom_gtc.r36_spectral_quotient import SpectralQuotient

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args();rows=[]
    for seed in list(range(36500,36508))+list(range(36600,36608)):
        i=seed%100;m=(2,3,4,6,12,18,30,36)[i];n=64 if i%2==0 else 128;rng=np.random.default_rng(seed)
        basis=rng.integers(0,m,(8,n),dtype=np.int64);coeff=rng.integers(0,m,(96,8));modes=coeff@basis%m;weights=rng.integers(-7,8,96)
        t=time.perf_counter();f=SpectralQuotient(m,n,modes,weights);compile_sec=time.perf_counter()-t
        known={tuple(k):c for k,c in zip(modes,coeff)}
        transform=np.array([known[tuple(k)] for k in f.modes],dtype=np.int64).reshape(-1,8)
        rr=random.Random(seed);base=rng.integers(0,m,(64,n));period=np.array([f.chart.sample_character(rr) for _ in range(4096)])
        batch={"repeated":(base[np.arange(4096)%64]+period)%m,"iid":rng.integers(0,m,(4096,n))};results={}
        for name,x in batch.items():
            assert np.array_equal(f.labels(x),f.unpack(f.packed_labels(x)))
            def privileged():
                z=x@basis.T%m;ph=z@transform.T%m
                u,inv=np.unique(ph,axis=0,return_inverse=True)
                return f._values_from_phases(u,inv),len(u)
            routes={"direct":lambda:f.evaluate_direct(x),"unpacked":lambda:f.evaluate_quotient(x),"packed":lambda:f.evaluate_packed(x),"known_basis":privileged}
            runs={k:[] for k in routes};v0=None
            for rep in range(3):
                order=list(routes);rr.shuffle(order)
                for k in order:
                    t=time.perf_counter();v,num=routes[k]();runs[k].append(time.perf_counter()-t)
                    if v0 is None:v0=v
                    assert np.array_equal(v,v0)
            med={k:statistics.median(v) for k,v in runs.items()}
            results[name]=dict(times=runs,median=med,direct_vs_packed=med["direct"]/med["packed"],unpacked_vs_packed=med["unpacked"]/med["packed"],known_vs_packed=med["known_basis"]/med["packed"])
        rows.append(dict(seed=seed,n=n,m=m,terms=len(f.weights),unpacked_coordinates=f.quotient_coordinates,
                         packed_coordinates=f.packed_coordinates,compile_seconds=compile_sec,results=results))
        print(seed,n,m,f.quotient_coordinates,f.packed_coordinates,[(k,round(v["direct_vs_packed"],2),round(v["known_vs_packed"],2)) for k,v in results.items()],flush=True)
    a.out.write_text(json.dumps(dict(rows=rows,scope="exact packed CRT quotient; privileged baseline given planted basis"),indent=2)+"\n")
if __name__=="__main__":main()
