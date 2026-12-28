"""Verify matching trie/DAG full training outcomes from named receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from benchmark_r4_hybrid_lifetime import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--trie',required=True);p.add_argument('--dag',required=True)
    args=p.parse_args();a=Path(args.trie);b=Path(args.dag)
    u=json.loads((a/'full-training-receipt.json').read_text())
    v=json.loads((b/'full-training-receipt.json').read_text())
    assert u['steps']==v['steps'] and u['batch']==v['batch'] and u['splits']==v['splits']
    answer=[]
    for x,y in zip(u['rows'],v['rows']):
        assert x['folder']==y['folder'] and x['seed']==y['seed']
        for r in y['arms']:
            s=next(z for z in x['arms'] if z['arm']==r['arm'])
            assert sha(a/s['weights_file'])==s['weight_sha256']
            assert sha(b/r['weights_file'])==r['weight_sha256']
            with np.load(a/s['weights_file'],allow_pickle=False) as t,np.load(b/r['weights_file'],allow_pickle=False) as d:
                assert set(t.files)==set(d.files)
                errs=[float(np.max(abs(t[k]-d[k]))) for k in t.files]
                neq=int(sum(np.count_nonzero(t[k]!=d[k]) for k in t.files))
                count=sum(t[k].size for k in t.files)
            row=dict(folder=y['folder'],arm=r['arm'],max_parameter_error=max(errs),nonidentical_params=neq,
                param_count=count,nll_delta=r['test']['nll']-s['test']['nll'],trie_training_seconds=s['train_seconds'],
                dag_training_seconds=r['train_seconds'],training_speedup=s['train_seconds']/r['train_seconds'])
            assert neq==0 and row['nll_delta']==0
            print(row);answer.append(row)
    (b/'matched-training-replay.json').write_text(json.dumps(answer,indent=2)+'\n')

if __name__=='__main__':main()
