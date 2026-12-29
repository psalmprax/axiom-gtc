"""Descriptive frozen architecture controls distinct from physical interventions."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from benchmark_direction7_causal_stem import evaluate
from benchmark_r37_stem_composition import ROOT,sha,from_common
from benchmark_r39_proof_training import generate,dh
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args();master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));out={'panels':[]}
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0];prior=json.loads((ROOT/'benchmarks/r40_stem'/f'training-{i}.json').read_text())['panels'][0]
        for seed in (41007+i,41027+i):
            hold=generate(seed,True);row={'panel':i,'seed':seed,'holdout_sha256':dh(hold),'arms':[]};out['panels'].append(row)
            for x in prior['arms']:
                ref=next(m for m in x['modes'] if m['mode']=='primitive');w=ROOT/'benchmarks/r40_stem'/ref['weights_file'];assert sha(w)==ref['weights_sha256']
                m=from_common(master['rows'][i],x['arm'],r['discovery'])[0];m.w=dict(np.load(w,allow_pickle=False));res,per,t,k=evaluate(m,hold)
                row['arms'].append({'arm':x['arm'],'weight_sha256':sha(w),'params':sum(v.size for v in m.w.values()),'metrics':res,'heldout_expression_metrics':per})
                print(i,seed,x['arm'],res['word_accuracy'],res['nll'],flush=True)
            a.out.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
