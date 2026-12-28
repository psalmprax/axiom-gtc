import argparse,json,itertools,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from axiom_gtc.r36_spectral_quotient import SpectralQuotient
from axiom_gtc.r36_certified_spectral_search import solve,verify,coherent_check

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args();rows=[]
    for i,seed in enumerate(range(36800,36812)):
        m=(2,3,4,6)[i%4];n=64 if i%2==0 else 128;r=4;rng=np.random.default_rng(seed)
        basis=np.concatenate((np.eye(r,dtype=int),rng.integers(0,m,(r,n-r))),axis=1)
        coeff=rng.integers(0,m,(96,r));weights=rng.integers(-9,10,96)
        modes=coeff@basis%m;t=time.perf_counter();f=SpectralQuotient(m,n,modes,weights);construction=time.perf_counter()-t
        t=time.perf_counter();cert,scores=solve(f);sec=time.perf_counter()-t
        # Privileged direct search over the known planted basis; independent
        # integer cosine table twice the real value of each character.
        cos={2:[2,-2],3:[2,-1,-1],4:[2,0,-2,0],6:[2,1,-1,-2,-1,1]}[m]
        t=time.perf_counter()
        z=np.array(list(itertools.product(range(m),repeat=r)),np.int64)
        direct=np.array(cos)[z@coeff.T%m]@weights
        known_best=int(np.max(direct));known_time=time.perf_counter()-t
        assert known_best==cert.optimum_twice
        assert cert.optimum_classes*cert.period_count==int(np.count_nonzero(direct==known_best))*m**(n-r)
        assert not verify(f,replace(cert,optimum_twice=cert.optimum_twice+1))
        qc=coherent_check(scores)
        rows.append(dict(seed=seed,n=n,m=m,ambient_candidates=m**n,certificate=asdict(cert),compile_seconds=construction,
                         verified_solve_seconds=sec,privileged_classical_seconds=known_time,coherent=qc))
        print(seed,n,m,cert.class_count,cert.optimum_classes,cert.optimum_twice,qc,flush=True)
    # refuse overlarge quotient rather than fake a certificate
    f=SpectralQuotient(2,20,np.eye(20,dtype=int),np.ones(20,dtype=int))
    try:solve(f);raise AssertionError("budget not enforced")
    except MemoryError:pass
    a.out.write_text(json.dumps(dict(rows=rows,oversized_refused=True,scope="exact structured quotient optimum plus coherent check; mark table construction included; no quantum search gain"),indent=2)+"\n")
if __name__=="__main__":main()
