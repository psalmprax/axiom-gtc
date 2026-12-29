"""Independently replay monotone incumbent proof/witness/minimum receipts."""
import gzip,hashlib,json
import numpy as np
from pathlib import Path
from axiom_gtc.r38_dependency_geometry import verify_values,ripple_word
from axiom_gtc.r39_proof_search import polynomial_verify,polynomial_eval
from benchmark_r39_witness_search import DOMAIN,generate_cases,fast_values
from benchmark_r39_polynomial_discovery import generate as generate_poly
from benchmark_r37_stem_composition import ROOT

def audit(c,row,name):
    cs=c['candidates'];costs=c['costs'];e=c['e'];live=set(range(len(cs)));inc=None;evals=0;proofs=0;neg=0
    for chk in row['checks']:
        i=chk['candidate'];assert i in live;live.remove(i)
        if chk['accepted']:
            if name=='finite':
                a=ripple_word(e,DOMAIN);b=ripple_word(cs[i],DOMAIN);assert np.array_equal(a,b)
            else:assert polynomial_verify(e,cs[i])[0]
            assert inc is None or costs[i]<costs[inc]
            inc=i;live={j for j in live if costs[j]<costs[i]};assert len(live)==chk['remaining_cheaper'];proofs+=1
        else:
            x=np.array([chk['witness']]);expected=chk['expected'];ids=sorted(live)
            if name=='finite':
                assert int(ripple_word(e,x)[0])==expected and int(ripple_word(cs[i],x)[0])!=expected
                vals=[int(v[0]) for v in fast_values((cs[j] for j in ids),x)]
            else:
                assert int(polynomial_eval(e,x)[0])==expected and int(polynomial_eval(cs[i],x)[0])!=expected
                vals=[int(polynomial_eval(cs[j],x)[0]) for j in ids]
            bad=[j for j,v in zip(ids,vals) if v!=expected];live.difference_update(bad);evals+=len(ids);neg+=1
            assert len(bad)==chk['sieved'] and len(live)==chk['remaining']
    assert inc==row['accepted'] and evals==row['witness_evaluations']
    minimum=inc is not None and not any(costs[i]<costs[inc] for i in live)
    assert minimum==row['pool_minimum']
    if minimum:assert costs[inc]==min(v for v,ok in zip(costs,c['truth']) if ok)
    return proofs,neg,evals,int(minimum)

def main():
    receipt=json.loads(gzip.decompress((ROOT/'benchmarks/r39_stem/monotone_search.json.gz').read_bytes()));tot=np.zeros(4,dtype=np.int64);runs=0
    for g in receipt['groups']:
        name=g['name'];cs=generate_cases(39007) if name=='finite' else generate_poly(39008)
        for c,r in zip(cs,g['cases']):
            assert hashlib.sha256(json.dumps(c['candidates'],separators=(',',':')).encode()).hexdigest()==r['candidate_sha256']
        routes=[g['exact_sample']['rows']]+[a['rows'] for p in g['panels'] for a in p['arms']]
        for route in routes:
            for c,rr in zip(cs,route):
                for b in (3,10):
                    a=rr[f'static_{b}'];z=rr[f'monotone_{b}'];assert z['saved']>=a['saved'];assert a['accepted'] is None or z['accepted'] is not None
                    tot+=audit(c,z,name);runs+=1
    print('Replayed monotone searches',runs,'accepted improvements, negative witnesses, exact sieve point evaluations, pool minima',tot.tolist())
if __name__=='__main__':main()
