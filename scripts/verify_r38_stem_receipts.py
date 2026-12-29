"""Recheck immutable checkpoint/ranker hashes and finite exact proof witnesses."""
import argparse,gzip,hashlib,itertools,json
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import cost,verify_values,ripple_word
from benchmark_r37_stem_composition import ROOT,sha,from_common
from benchmark_r37_stem_learned_composition import kernel
from benchmark_r38_proof_ranker import predict

def tup(e):
    return tuple(tup(x) if isinstance(x,list) else x for x in e)
def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def dataset_hash(cases):return hashlib.sha256(json.dumps(cases,separators=(',',':')).encode()).hexdigest()
def audit(cases,rows,n,full):
    dom=np.array(list(itertools.product(range(8),repeat=n)));yes=no=0
    for c,r in zip(cases,rows):
        e=tup(c['expression']);v=verify_values(e,dom);assert np.array_equal(v,ripple_word(e,dom))
        assert np.array_equal(v[c['heldout_ids']],r['heldout_labels'])
        for i,(cand,ok) in enumerate(zip(c['candidates'],r['truth'])):
            z=tup(cand);assert cost(z)<cost(e)
            if ok:
                b=verify_values(z,dom);assert np.array_equal(b,v) and np.array_equal(b,ripple_word(z,dom));yes+=1
            elif full or i%31==0:
                if 'counterexamples' in r:w=r['counterexamples'][i];xs=np.array([w['inputs']])
                else:xs=dom[[r['counterexample_domain_indices'][i]]]
                a=verify_values(e,xs);b=verify_values(z,xs)
                assert a[0]!=b[0] and np.array_equal(a,ripple_word(e,xs)) and np.array_equal(b,ripple_word(z,xs));no+=1
    return yes,no

def main():
    q=argparse.ArgumentParser();q.add_argument('--root',type=Path,default=ROOT/'benchmarks/r38_stem');q.add_argument('--full',action='store_true');a=q.parse_args()
    p=a.root;r=load(p/'results.json.gz');rr=load(p/'proof_ranker_results.json.gz');s=load(p/'shared_geometry_results.json.gz')
    assert dataset_hash(r['cases'])==r['dataset_sha256'];assert dataset_hash(rr['train_cases'])==rr['train_sha256']
    assert dataset_hash(rr['test_cases'])==rr['test_sha256'];assert dataset_hash(s['cases'])==s['dataset_sha256']
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';orig=json.loads((source/'receipt.json').read_text())['rows'][0]
        for j,arm in enumerate(orig['arms']):
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],orig['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            rank=rr['panels'][i]['arms'][j];assert rank['weight_sha256']==arm['weight_sha256'];p0=p/rank['ranker_file'];assert sha(p0)==rank['ranker_sha256']
            f=dict(np.load(p0,allow_pickle=False));assert np.isfinite(predict(np.zeros((1,12)),f)).all()
            assert s['panels'][i]['arms'][j]['ranker_sha256']==rank['ranker_sha256']
    checks=[audit(r['cases'],r['verification'],3,a.full),audit(rr['train_cases'],rr['train_verification'],3,a.full),
            audit(rr['test_cases'],rr['test_verification'],3,a.full),audit(s['cases'],s['verification'],4,a.full)]
    print('six checkpoint+ranker hashes replayed; finite proofs and counterexamples replayed',checks,'TOTAL',tuple(map(sum,zip(*checks))))
if __name__=='__main__':main()
