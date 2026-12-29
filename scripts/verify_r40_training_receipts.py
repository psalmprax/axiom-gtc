"""Replay R40 actual checkpoints without altering historic R33 implementation."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from axiom_gtc.r40_proof_gradient import probability_kernel,ProofVJPTransformer
from benchmark_r40_proof_gradient import model_logits,check_full_vjp
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import primitive_inputs
def main():
    q=argparse.ArgumentParser();q.add_argument('--root',type=Path,default=ROOT/'benchmarks/r40_stem');a=q.parse_args()
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));hold=generate(40002,True);count=0;worst=0.;vjp=0.
    for i in range(2):
        receipt=json.loads((a.root/f'training-{i}.json').read_text());assert receipt['holdout_sha256']==dh(hold)
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';orig=json.loads((source/'receipt.json').read_text())['rows'][0]
        prior=json.loads((ROOT/'benchmarks/r39_stem'/f'guarded-{i}.json').read_text())['panels'][0]
        for arm in receipt['panels'][0]['arms']:
            p=next(x for x in prior['arms'] if x['arm']==arm['arm']);ref=next(m for m in p['modes'] if m['mode']=='uniform')
            w=ROOT/'benchmarks/r39_stem'/ref['weights_file'];assert sha(w)==arm['source_sha256'];base=from_common(master['rows'][i],arm['arm'],orig['discovery'])[0]
            m=ProofVJPTransformer(dict(np.load(w,allow_pickle=False)),base.engine);vjp=max(vjp,check_full_vjp(m,primitive_inputs()))
            for mode in arm['modes']:
                p=a.root/mode['weights_file'];assert sha(p)==mode['weights_sha256'];m.w=dict(np.load(p,allow_pickle=False));q,k=probability_kernel(model_logits(m,primitive_inputs()))
                assert hashlib.sha256(k.astype('<f8').tobytes()).hexdigest()==mode['kernel_sha256']
                res=assess(hold,k);expected=mode['after'];assert res['word_hits']==expected['word_hits'] and res['bit_hits']==expected['bit_hits']
                err=abs(res['nll']-expected['nll']);assert err<1e-12;worst=max(worst,err);count+=1
    print('Replayed',count,'actual checkpoints; exact heldout word/bit counts; max NLL discrepancy',worst,'independent opt-in VJP finite difference max',vjp)
if __name__=='__main__':main()
