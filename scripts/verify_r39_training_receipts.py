"""Reproduce all saved R39 neural and calibration heldout receipts."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r39_calibration import calibrated
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel
def main():
    q=argparse.ArgumentParser();q.add_argument('--root',type=Path,default=ROOT/'benchmarks/r39_stem');a=q.parse_args()
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));count=0;worst=0.
    for prefix,seed in (('training',39002),('guarded',39005),('calibration',39010)):
        hold=generate(seed,True)
        for i in range(2):
            r=json.loads((a.root/f'{prefix}-{i}.json').read_text());assert dh(hold)==r['holdout_sha256']
            source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';orig=json.loads((source/'receipt.json').read_text())['rows'][0]
            for arm in r['panels'][0]['arms']:
                ref=next(x for x in orig['arms'] if x['arm']==arm['arm']);w=source/ref['weights_file'];assert sha(w)==arm['source_sha256']
                model=from_common(master['rows'][i],arm['arm'],orig['discovery'])[0]
                for mode in arm['modes']:
                    p=a.root/mode['weights_file'];assert sha(p)==mode['weights_sha256']
                    if prefix=='calibration':
                        model.w=dict(np.load(w,allow_pickle=False));t,k=kernel(model)
                        t,k=calibrated(t,np.load(p,allow_pickle=False)['log_scales'])
                    else:model.w=dict(np.load(p,allow_pickle=False));t,k=kernel(model)
                    assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==mode['kernel_sha256']
                    got=assess(hold,k);expected=mode['after'];assert got['word_hits']==expected['word_hits'] and got['bit_hits']==expected['bit_hits']
                    err=abs(got['nll']-expected['nll']);assert err<1e-12;worst=max(worst,err);count+=1
    print('Replayed',count,'actual archived derivative checkpoints/calibration binaries; all heldout word and bit counts exact; max NLL discrepancy',worst)
if __name__=='__main__':main()
