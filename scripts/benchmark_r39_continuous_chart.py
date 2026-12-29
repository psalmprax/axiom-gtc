import json,time,hashlib,random
from pathlib import Path
from fractions import Fraction
from axiom_gtc.r39_phase_chart import synthesize_continuous_chart,_tour
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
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
        seed=390702+100*structured+10*n;rng=random.Random(seed+1)
        p=tuple(('R',0,m,A(Fraction(rng.randrange(1,23),37),Fraction(rng.randrange(-17,18),29))) for _,_,m,_ in fixture(n,seed,structured))
        _tour.cache_clear();t=time.perf_counter();r=synthesize_continuous_chart(n,p);elapsed=time.perf_counter()-t
        res={k:list(o['cost']) for k,o in r['options'].items()};base=res['r38_walk']
        free=min((k for k in res if k=='r38_walk' or k.startswith('chart0-')),key=lambda k:(res[k][1],res[k][2]))
        chosen=min((k for k,v in res.items() if v[2]<=base[2]),key=lambda k:(res[k][1],res[k][2]))
        assert res[chosen][0]==base[0] and res[chosen][1]<=base[1] and res[chosen][2]<=base[2]
        out.append(dict(n=n,seed=seed,structured=structured,law_sha256=hashlib.sha256(repr(p).encode()).hexdigest(),resources=res,chartfree=free,selected=chosen,elapsed=elapsed,proof=True))
        print(n,structured,base,res[free],res[chosen],chosen,flush=True)
(Path(__file__).resolve().parents[1]/'benchmarks/r39/continuous_chart_receipt.json').write_text(json.dumps(dict(rows=out),indent=2)+'\n')
