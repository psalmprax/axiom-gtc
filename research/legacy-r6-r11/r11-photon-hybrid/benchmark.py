import json,sys,time,statistics,hashlib,gzip
from pathlib import Path
from math import prod,factorial
from compiler import *
from fixtures import data

def candidates(spec,groups):
    k=sum(spec['inputs']);domain=spec['domain']
    if domain=='fourier':return ['fourier-raw','fourier-sym']+(['fourier-crt'] if crt_pair(len(spec['inputs'])) else [])
    if domain=='cyclotomic':return ['permanent','sym-permanent']
    result=['frontier']
    if k<=14:result+=['permanent','sym-permanent']
    if len(groups)>1:result+=['factor']
    return result

def run(spec,qs,forced):
    plan=compile_plan(spec,len(qs),forced)
    values=[];refused=0
    for q in qs:
        try:values.append(plan.coefficient(q))
        except gf.CapExceeded:values.append(None);refused+=1
    return values,plan.stats(),refused

def time_arm(spec,qs,forced,reps=3):
    ts=[]
    for _ in range(reps):
        gf.amp.cache_clear();cf.mul.cache_clear()
        t=time.perf_counter();v,stats,r=run(spec,qs,forced);ts.append(time.perf_counter()-t)
    return v,dict(seconds=ts,median=statistics.median(ts),stats=stats,refusals=r)

def independent(spec,groups,qs):
    domain=spec['domain'];inp=spec['inputs']
    if domain=='fourier':
        # Labelled permutation is factorial; freeze first 32 exact checks.
        out=[]
        for q in qs[:32]:
            c=pf.permanent_reference(len(inp),pf.occupations(inp),pf.occupations(q))
            den=prod(factorial(x) for x in q);assert not any(v%den for v in c);out.append(tuple(v//den for v in c))
        return out
    if domain=='cyclotomic':
        a,_=cf.transfer(spec['layers'],len(inp));return [cf.reference(a,inp,q) for q in qs[:64]]
    # Independent reference per known fixture component; explicit sequential
    # full propagation for >8 photons, otherwise labelled permutations.
    refs=[]
    for ws in groups:
        layer=local_layers(spec['layers'],ws,domain);n=tuple(inp[w] for w in ws)
        if sum(n)<=8:refs.append((ws,n,gs.transfer(layer,len(n)),None))
        else:
            g,_=gf.Network(layer,n).propagate(cap=400000);refs.append((ws,n,None,g))
    out=[]
    for q in qs:
        v=gf.GI(1)
        for ws,n,a,g in refs:
            local=tuple(q[w] for w in ws)
            if sum(local)!=sum(n):v=gf.GI(0);break
            x=gf.as_gi(g.get(local,0)) if g is not None else gs.permanent_reference(a,n,local)
            v=v*x
            if not v:break
        out.append(v)
    return out

def main(out):
    frozen=Path('fixtures.json');raw=frozen.read_bytes() if frozen.exists() else gzip.decompress(Path('fixtures.json.gz').read_bytes());fixtures=json.loads(raw)
    report=dict(scope="Exact optical portfolio on fixed mixed workloads; no universal speedup, hardware, physical discovery claim",
        fixture_sha256=hashlib.sha256(raw).hexdigest(),
        source_sha256={f:hashlib.sha256((Path(f) if Path(f).exists() else Path("../photon-common")/f).read_bytes()).hexdigest() for f in ('compiler.py','benchmark.py','fixtures.py','frontier.py','symmetry.py','constants.py','prime_photon.py')},cases=[])
    for case in fixtures:
        spec,groups=data(case);qs=[tuple(q) for q in case['outputs']]
        assert hashlib.sha256(repr(spec).encode()).hexdigest()==case['spec_hash']
        assert list(spec['inputs'])==case['inputs_frozen']
        values,auto=time_arm(spec,qs,None);exact=independent(spec,groups,qs)
        assert values[:len(exact)]==exact
        arms={}
        for arm in candidates(spec,groups):
            # Avoid redundant remeasurement of the exact selected route only
            # when no structural factoring distinction exists.
            v,e=time_arm(spec,qs,arm)
            assert all(a==b for a,b in zip(values,v) if a is not None and b is not None)
            arms[arm]=e
        best=min((e['median'],a) for a,e in arms.items() if not e['refusals'])
        if auto['refusals']:raise RuntimeError('automatic route refused frozen case')
        result=dict(name=case['name'],kind=case['kind'],domain=spec['domain'],modes=len(spec['inputs']),photons=sum(spec['inputs']),queries=len(qs),independent_checks=len(exact),output_sha256=hashlib.sha256(repr(values).encode()).hexdigest(),automatic=auto,forced=arms,fastest_forced=best[1],automatic_over_best_time=auto['median']/best[0])
        report['cases'].append(result);Path(out).write_text(json.dumps(report,indent=2)+'\n')
        print(case['name'],auto['stats']['route'],best[1],result['automatic_over_best_time'],file=sys.stderr,flush=True)
if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else 'receipt.json')
