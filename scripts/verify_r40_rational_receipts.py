"""Reproduce every typed rational proof/witness and sieve certificate."""
import hashlib,gzip,json
from pathlib import Path
from axiom_gtc.r40_rational_proof import *
from benchmark_r40_rational_discovery import generate
from benchmark_r37_stem_composition import ROOT

def audit(c,row,monotone):
    cs=c['candidates'];costs=c['costs'];e=c['e'];live=set(range(len(cs)));inc=None;evals=0;ok=bad=0;aliases=0;domains=0;algebraic=0
    for chk in row['checks']:
        i=chk['candidate'];assert i in live;live.remove(i)
        if chk['accepted']:
            yes,ce,p=rational_verify(e,cs[i]);assert yes and p==chk['certificate']
            assert inc is None or costs[i]<costs[inc];inc=i;ok+=1
            if monotone:live={j for j in live if costs[j]<costs[i]}
            assert len(live)==chk['remaining_cheaper']
        else:
            w=chk['witness'];expected=tuple(chk['expected']);a,b=witness_signatures([e,cs[i]],w);assert a==expected and a!=b
            yes,ce,p=rational_verify(e,cs[i]);assert not yes and p['domain_equal']==chk['domain_equal'];bad+=1
            aliases+=c['alias'][i];domains+=not p['domain_equal'];algebraic+=w[0]=='alg'
            ids=sorted(live) if monotone else [];v=witness_signatures([cs[j] for j in ids],w)
            rejected=[j for j,z in zip(ids,v) if z!=expected];live.difference_update(rejected);evals+=len(ids)
            assert len(rejected)==chk['sieved'] and len(live)==chk['remaining']
    assert inc==row['accepted'] and evals==row['witness_evaluations']
    minimum=bool(monotone and inc is not None and not any(costs[i]<costs[inc] for i in live))
    assert minimum==row['pool_minimum']
    if minimum:assert costs[inc]==min(v for v,ok in zip(costs,c['truth']) if ok)
    return (ok,bad,evals,int(minimum),aliases,domains,algebraic)
def main():
    receipt=json.loads(gzip.decompress((ROOT/'benchmarks/r40_stem/rational_discovery.json.gz').read_bytes()));cases=generate()
    for c,r in zip(cases,receipt['cases']):
        assert hashlib.sha256(json.dumps(c['candidates'],separators=(',',':')).encode()).hexdigest()==r['candidates_sha256']
    routes=[receipt['exact_sample']['rows']]+[a['rows'] for p in receipt['panels'] for a in p['arms']];tot=[0]*7;runs=0
    for route in routes:
        for c,rr in zip(cases,route):
            for b in (3,10):
                a=rr[f'static_{b}'];z=rr[f'monotone_{b}'];assert z['saved']>=a['saved'];assert a['accepted'] is None or z['accepted'] is not None
                for row,monotone in ((a,False),(z,True)):
                    z0=audit(c,row,monotone);tot=[x+y for x,y in zip(tot,z0)];runs+=1
    print('Replayed typed searches',runs,'accepted improvements, rejected witnesses, exact sieve point evaluations, pool minima, canceled-value aliases, domain mismatches, algebraic witnesses',tot)
if __name__=='__main__':main()
