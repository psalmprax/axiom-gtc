import hashlib,json,random,time,statistics,tracemalloc
from pathlib import Path
from fractions import Fraction
from prime_photon import *
def mass(f):
    terms=[Fraction(0)]*f.n
    count=filter_count=actual_zero=0
    for q in compositions(len(f.ins),f.n):
        c=f.coefficient(q);ref=permanent_reference(f.n,f.ins,occupations(q))
        assert c==ref and f.coefficient(q,False)==ref
        count+=1;filter_count+=f.suppressed(q);actual_zero+=not any(ref)
        den=f.normalization_square(q)
        for i,x in enumerate(c):
            for j,y in enumerate(c):
                terms[(i-j)%f.n]+=Fraction(x*y,den)
    # reduce rational polynomial exactly
    total=reduce_root(terms,f.n)
    assert total==(1,)+(0,)*(len(total)-1)
    return dict(modes=f.n,photons=len(f.ins),period=f.t,subgroup_order=f.order,outputs=count,provably_suppressed=filter_count,actual_zero=actual_zero,exact_probability_mass=[str(x) for x in total])
def timed(f,qs,filtered):
    ts=[]
    for _ in range(3):
        t=time.perf_counter();v=[f.coefficient(q,filtered) for q in qs];ts.append(time.perf_counter()-t)
    return v,statistics.median(ts)
def benchmark_case(n,k,seed,periodic):
    rng=random.Random(seed)
    qlist=[]
    for _ in range(384):
        q=[0]*n
        for j in range(k):q[rng.randrange(n)]+=1
        qlist.append(tuple(q))
    if periodic:inputs=orbit_input(n,k)
    else:
        rng=random.Random(seed+1)
        while True:
            active=set(rng.sample(range(n),k));inputs=tuple(int(i in active) for i in range(n))
            if period(inputs)==n:break
    f=Fourier(inputs)
    raw,rt=timed(f,qlist,False);filtered,ft=timed(f,qlist,True)
    assert raw==filtered
    for q,c in zip(qlist[:64],raw):assert c==permanent_reference(n,f.ins,occupations(q))
    return dict(modes=n,photons=k,prime_factors=factorization(n),period=f.t,subgroup_order=f.order,inputs=inputs,seed=seed,queries=len(qlist),proved_suppressed=sum(f.suppressed(q) for q in qlist),actual_zero=sum(not any(x) for x in raw),independent_permutations=64,raw_seconds=rt,filtered_seconds=ft,ratio=rt/ft)
def main():
    report={'scope':'exact ideal Fourier interferometers; translation symmetry suppression, not universal prime-index acceleration',
            'source_sha256':{f:hashlib.sha256((Path(f) if Path(f).exists() else Path("../photon-common")/f).read_bytes()).hexdigest() for f in ('prime_photon.py','benchmark.py','test_prime_photon.py')}}
    report['exhaustive']=[mass(Fourier(orbit_input(n,k))) for n,k in [(6,3),(10,2),(15,3)]]
    report['exhaustive'] += [mass(Fourier((1,1,1,0,0,0))),mass(Fourier((1,1,1,0,0,0,0)))]
    report['crt']=[dict(a=a,b=b,phase_checks=(a*b)**2,all_matched=all(crt_exponent(j,k,a,b)==j*k%(a*b) for j in range(a*b) for k in range(a*b)),direct_single_photon_scalar_terms=(a*b)**2,separable_scalar_terms=a*b*(a+b)) for a,b in [(2,3),(3,5),(5,7),(4,9)]]
    report['benchmark']=[benchmark_case(n,k,83100+n,periodic) for n,k,periodic in [(30,5,True),(30,5,False),(35,7,True),(35,7,False),(37,7,False)]]
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
