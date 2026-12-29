"""Replay completed full-weight and constrained calibration trust receipts."""
import gzip,hashlib,json
import numpy as np
from axiom_gtc.r40_proof_gradient import probability_kernel
from benchmark_r40_calibration_trust import calibrate
from benchmark_r40_proof_gradient import model_logits
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import primitive_inputs
def main():
    root=ROOT/'benchmarks/r40_stem';master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));count=0;worst=0.
    for prefix,seed in (('trust',40006),('calibration-trust',40008)):
        hold=generate(seed,True)
        for i in range(2):
            r=json.loads((root/f'{prefix}-{i}.json').read_text());assert r['holdout_sha256']==dh(hold)
            src=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';orig=json.loads((src/'receipt.json').read_text())['rows'][0];prior=json.loads((ROOT/'benchmarks/r39_stem'/f'guarded-{i}.json').read_text())['panels'][0]
            for arm in r['panels'][0]['arms']:
                p=next(x for x in prior['arms'] if x['arm']==arm['arm']);ref=next(m for m in p['modes'] if m['mode']=='uniform');w=ROOT/'benchmarks/r39_stem'/ref['weights_file'];assert sha(w)==arm['source_sha256']
                model=from_common(master['rows'][i],arm['arm'],orig['discovery'])[0]
                for mode in arm['modes']:
                    p=root/mode['weights_file'];assert sha(p)==mode['weights_sha256']
                    if prefix=='trust':model.w=dict(np.load(p,allow_pickle=False));q,k=probability_kernel(model_logits(model,primitive_inputs()))
                    else:model.w=dict(np.load(w,allow_pickle=False));q,k=calibrate(model_logits(model,primitive_inputs()),np.load(p,allow_pickle=False)['parameters'])
                    assert hashlib.sha256(k.astype('<f8').tobytes()).hexdigest()==mode['kernel_sha256']
                    m=assess(hold,k);e=mode['after'];assert m['word_hits']==e['word_hits'] and m['bit_hits']==e['bit_hits']
                    err=abs(m['nll']-e['nll']);assert err<1e-12;worst=max(worst,err);count+=1
    print('Replayed completed trust receipts',count,'exact counts; max NLL discrepancy',worst)
if __name__=='__main__':main()
