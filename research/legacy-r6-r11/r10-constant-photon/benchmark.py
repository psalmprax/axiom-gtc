import hashlib,json,random,time,statistics,sys
from pathlib import Path
from constants import *

def timeit(f,reps=3):
    ts=[]
    for _ in range(reps):
        mul.cache_clear()
        t=time.perf_counter();v=f();ts.append(time.perf_counter()-t)
    return v,statistics.median(ts)
def sample(m,n,k,seed):
    rng=random.Random(seed);out=[]
    for _ in range(k):
        q=[0]*m
        for j in range(n):q[rng.randrange(m)]+=1
        out.append(tuple(q))
    return out

def connected(a):
    rows=set();cols=set();todo=[0]
    while todo:
        j=todo.pop()
        if j in cols:continue
        cols.add(j)
        for i,row in enumerate(a):
            if i not in rows and any(row[j]):
                rows.add(i);todo.extend(k for k,x in enumerate(row) if any(x) and k not in cols)
    return len(cols)==len(a)==len(rows)

def run(d,kind,seed):
    m=5*(1<<d);inp=(1,)*5+(0,)*(m-5);r=random.Random(seed+1)
    labels=None;mixer='rational' if kind=='rational' else 'golden'
    if kind=='shuffled-input':
        ids=set(r.sample(range(m),5));inp=tuple(int(j in ids) for j in range(m))
    if kind=='relabeled':
        labels=list(range(m));r.shuffle(labels)
        q=[0]*m
        for j,x in enumerate(inp):q[labels[j]]=x
        inp=tuple(q)
    layers=layers_for(d,mixer,kind=='gate-perturbed',labels)
    a,norm=transfer(layers,m);assert connected(a)
    ss,info=discover(a,layers,inp);old,oi=discover(a,layers,inp,(0,5,10,15))
    qs=sample(m,5,384,seed)
    raw,rt=timeit(lambda:[coefficient(a,inp,q) for q in qs])
    filt,ft=timeit(lambda:[filtered(a,inp,q,ss) for q in qs])
    prior,pt=timeit(lambda:[filtered(a,inp,q,old) for q in qs])
    assert raw==filt==prior
    for q,c in zip(qs[:96],raw):assert c==reference(a,inp,q)
    orbitchecks=0
    for q,c in zip(qs[:16],raw):
        for s in ss:
            assert reference(a,inp,s.transform(q))==mul(root(s.character(q)),c)
            orbitchecks+=1
    _,setup=timeit(lambda:discover(a,layers,inp))
    _,old_setup=timeit(lambda:discover(a,layers,inp,(0,5,10,15)))
    return dict(modes=m,photons=5,depth=len(layers),kind=kind,seed=seed,queries=len(qs),independent_permutations=96,phase_orbit_checks=orbitchecks,
        guaranteed_zeros=sum(any(s.suppresses(q) for s in ss) for q in qs),r9_restricted_zeros=sum(any(s.suppresses(q) for s in old) for q in qs),
        actual_zeros=sum(c==ZERO for c in raw),discovery=info,r9_discovery=oi,raw_seconds=rt,filtered_seconds=ft,restricted_seconds=pt,
        discovery_seconds=setup,restricted_discovery_seconds=old_setup,query_ratio=rt/ft,ratio_including_discovery=rt/(setup+ft),ratio_vs_restricted_including_discovery=(old_setup+pt)/(setup+ft),normalization_scale=norm,connected=True)

def main(out):
    report=dict(scope="Exact ideal passive connected 5 x binary-coordinate networks; fifth-root phase characters; golden mixer as controlled algebraic amplitude, no special constant physics claim",
        source_sha256={f:hashlib.sha256((Path(f) if Path(f).exists() else Path("../photon-common")/f).read_bytes()).hexdigest() for f in ('constants.py','prime_photon.py','benchmark.py','test_constants.py')},cases=[])
    for d,kind in [(1,'golden'),(2,'golden'),(2,'rational'),(2,'shuffled-input'),(2,'gate-perturbed'),(2,'relabeled'),(3,'golden')]:
        case=run(d,kind,101000+d);report['cases'].append(case)
        print(d,kind,case['guaranteed_zeros'],case['actual_zeros'],case['query_ratio'],case['ratio_including_discovery'],file=sys.stderr,flush=True)
        Path(out).write_text(json.dumps(report,indent=2)+'\n')
if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else 'receipt.json')
