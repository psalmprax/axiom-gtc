import hashlib,json,random,time,statistics,sys
from pathlib import Path
from fractions import Fraction
from symmetry import *
from frontier import CapExceeded

def panel(m,k,seed,n):
    rng=random.Random(seed);out=[]
    for _ in range(n):
        q=[0]*m
        for j in range(k):q[rng.randrange(m)]+=1
        out.append(tuple(q))
    return out

def perturb(layers):
    ll=list(layers);row=list(ll[0]);i,j,g=row[0];row[0]=(i,j,C if g==H else H);ll[0]=tuple(row);return tuple(ll)

def inputs_for(d,kind,seed):
    m=1<<d;inp=tuple(int(j&~6==0) for j in range(m))
    if kind=='shuffled-input':
        rng=random.Random(seed)
        while True:
            active=set(rng.sample(range(m),4));inp=tuple(int(j in active) for j in range(m))
            n=Network(cube_layers(d,extra=(0,)),inp)
            if not discover(n)[1]:break
    return inp

def timeit(f,repeat=3):
    vals=[]
    for _ in range(repeat):
        t=time.perf_counter();v=f();vals.append(time.perf_counter()-t)
    return v,statistics.median(vals)

def dp_case(d,kind,seed):
    m=1<<d;inp=inputs_for(d,kind,seed);layers=cube_layers(d,extra=(0,))
    if kind=='gate-perturbed':layers=perturb(layers)
    if kind=='relabeled-periodic':
        rng=random.Random(seed+1);labels=list(range(m));rng.shuffle(labels)
        layers=cube_layers(d,extra=(0,),shuffle=labels)
        n=[0]*m
        for j,x in enumerate(inp):n[labels[j]]=x
        inp=tuple(n)
    qs=panel(m,4,seed,768)
    net=Network(layers,inp);a,s,info=discover(net)
    def raw():return [permanent_dp(a,inp,q) for q in qs]
    def filtered():return [GI(0) if suppressor(s,q) else permanent_dp(a,inp,q) for q in qs]
    r,rt=timeit(raw);f,ft=timeit(filtered)
    assert r==f
    for q,c in zip(qs[:96],r):assert c==permanent_reference(a,inp,q)
    # independently check transfer symmetry on sampled output occupations and coefficient phases.
    checks=0
    for q,c in zip(qs[:24],r):
        for sym in s:
            assert permanent_reference(a,inp,sym.transform(q))==ROOTS[sym.character(q)]*c
            checks+=1
    _,setup=timeit(lambda:discover(Network(layers,inp)))
    return dict(modes=m,photons=4,depth=len(layers),kind=kind,seed=seed,queries=len(qs),independent_permutations=96,phase_orbit_checks=checks,
        guaranteed_zeros=sum(suppressor(s,q) is not None for q in qs),actual_zeros=sum(not c for c in r),
        discovery=info,discovery_seconds=setup,raw_query_seconds=rt,filtered_query_seconds=ft,query_only_ratio=rt/ft,ratio_including_symmetry_setup=rt/(setup+ft))

def frontier_case(d,kind,seed,count):
    m=1<<d;inp=inputs_for(d,kind,seed);layers=cube_layers(d,extra=(0,))
    if kind=='gate-perturbed':layers=perturb(layers)
    qs=panel(m,4,seed,count);f=FilteredNetwork(layers,inp)
    # Compare exact contraction outputs, refusing cap-exceeded cases rather than
    # reporting them as computed. Independent permanent checks all outputs.
    def raw():
        net=Network(layers,inp);out=[]
        for q in qs:
            try:out.append(as_gi(net.query(q)[0]))
            except CapExceeded:out.append(None)
        return out
    def filt():
        net=FilteredNetwork(layers,inp);out=[]
        for q in qs:
            try:out.append(net.query(q))
            except CapExceeded:out.append((None,dict(reason="cap")))
        return out
    r,rt=timeit(raw,2);v,ft=timeit(filt,2)
    ref=[permanent_reference(f.transfer,inp,q) for q in qs]
    for a,(b,stats),c in zip(r,v,ref):
        if a is not None:assert a==c
        if b is not None:assert b==c
    return dict(modes=m,depth=len(layers),kind=kind,seed=seed,queries=count,guaranteed_zeros=sum(s["reason"]=="exact_symmetry" for _,s in v),
        raw_cap_refusals=sum(x is None for x in r),filtered_cap_refusals=sum(x is None for x,_ in v),independent_permutation_checks=count,
        raw_setup_query_seconds=rt,filtered_setup_query_seconds=ft,ratio=rt/ft,discovery=f.info)

def main(out):
    report=dict(scope="Exact monomial symmetry from actual layered ideal passive transfer; no universal speedup or hardware claim",
        source_sha256={f:hashlib.sha256((Path(f) if Path(f).exists() else Path("../photon-common")/f).read_bytes()).hexdigest() for f in ("symmetry.py","frontier.py","benchmark.py","test_symmetry.py")},dp=[],frontier=[])
    for d,kind in [(3,'periodic'),(4,'periodic'),(4,'shuffled-input'),(4,'gate-perturbed'),(4,'relabeled-periodic'),(5,'periodic'),(6,'periodic')]:
        case=dp_case(d,kind,97000+d);report['dp'].append(case)
        print(d,kind,case['guaranteed_zeros'],case['query_only_ratio'],case['ratio_including_symmetry_setup'],file=sys.stderr,flush=True)
        Path(out).write_text(json.dumps(report,indent=2)+'\n')
    for d,kind,n in [(3,'periodic',128),(4,'periodic',128),(4,'shuffled-input',128),(4,'gate-perturbed',128),(5,'periodic',64),(6,'periodic',32)]:
        case=frontier_case(d,kind,97100+d,n);report['frontier'].append(case)
        print('frontier',d,kind,case['guaranteed_zeros'],case['ratio'],file=sys.stderr,flush=True)
        Path(out).write_text(json.dumps(report,indent=2)+'\n')
if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else 'receipt.json')
