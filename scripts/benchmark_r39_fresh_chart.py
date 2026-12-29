import json,time,hashlib,random
from pathlib import Path
from axiom_gtc.r39_phase_chart import synthesize_phase_chart,_tour
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
ROOT=Path(__file__).resolve().parents[1]
def fixture(n,seed,structured):
    rng=random.Random(seed);rows=[1<<i for i in range(n)]
    if structured:
        # Nontrivial invertible chart; generate parities in hidden coordinates.
        for _ in range(3*n):
            c,t=rng.sample(range(n),2);rows[t]^=rows[c]
    coeff={};count=min(4*n,120)
    while len(coeff)<count:
        if structured:
            m=0
            for i in rng.sample(range(n),rng.randint(1,min(4,n))):m^=rows[i]
        else:m=rng.randrange(1,1<<n)
        coeff[m]=rng.randrange(1,8)
    return tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(coeff.items()))
out=[]
for structured in (True,False):
    for n in (8,16,32,64):
        for repeat in (0,1):
            seed=390601+100*structured+10*n+repeat;p=fixture(n,seed,structured);_tour.cache_clear()
            t=time.perf_counter();r=synthesize_phase_chart(n,p);elapsed=time.perf_counter()-t
            res={k:list(o['cost']) for k,o in r['options'].items()};base=res['r38_walk']
            chartfree=min((k for k in res if k=='r38_walk' or k.startswith('chart0-')),key=lambda k:(res[k][1],res[k][2]))
            selected=min((k for k,v in res.items() if v[2]<=base[2]),key=lambda k:(res[k][1],res[k][2]))
            assert res[selected][0]==base[0] and res[selected][1]<=base[1] and res[selected][2]<=base[2]
            out.append(dict(n=n,seed=seed,structured=structured,law_sha256=hashlib.sha256(repr(p).encode()).hexdigest(),resources=res,chartfree=chartfree,selected=selected,elapsed=elapsed,proof=True))
            print(n,structured,seed,base,res[chartfree],res[selected],selected,flush=True)
(ROOT/'benchmarks/r39/fresh_chart_receipt.json').write_text(json.dumps(dict(rows=out),indent=2)+'\n')
