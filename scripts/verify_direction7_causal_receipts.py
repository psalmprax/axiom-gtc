"""Reproduce all fixed and retrained causal checkpoints and heldout effects."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from benchmark_direction7_causal_stem import make_model,evaluate,effects
from benchmark_r37_stem_composition import ROOT,sha
from benchmark_r39_proof_training import generate,dh

def main():
    q=argparse.ArgumentParser();q.add_argument('folder',type=Path);a=q.parse_args();d=a.folder;master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));count=0;fixed=0;max_nll=0.
    for p in sorted(d.glob('receipt-*.json.gz')):
        r=json.loads(gzip.decompress(p.read_bytes()));off=r.get('seedoffset',0)
        for panel in r['panels']:
            i=panel['panel'];hold=generate(41007+i+off,True);assert dh(hold)==panel['heldout_sha256']
            source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';orig=json.loads((source/'receipt.json').read_text())['rows'][0]
            if panel['fixed']:
                prior=json.loads((ROOT/'benchmarks/r40_stem'/f'training-{i}.json').read_text())['panels'][0];row=next(x for x in prior['arms'] if x['arm']=='common-quantum-split');ref=next(m for m in row['modes'] if m['mode']=='primitive')
                w=ROOT/'benchmarks/r40_stem'/ref['weights_file']
                for arm in panel['fixed']:
                    assert sha(w)==arm['source_sha256'];m,cfg=make_model(master['rows'][i],orig,'zz',arm['mode']);m.w=dict(np.load(w,allow_pickle=False));res,per,t,k=evaluate(m,hold)
                    assert res['word_hits']==arm['heldout']['word_hits'] and res['bit_hits']==arm['heldout']['bit_hits'];err=abs(res['nll']-arm['heldout']['nll']);assert err<1e-12;max_nll=max(max_nll,err);fixed+=1
                assert effects(panel['fixed'],41200+i)==panel['fixed_effects']
            for group in panel['designs']:
                for arm in group['arms']:
                    m,cfg=make_model(master['rows'][i],orig,group['design'],arm['mode']);w=d/arm['weights_file'];assert sha(w)==arm['weights_sha256'];m.w=dict(np.load(w,allow_pickle=False));res,per,t,k=evaluate(m,hold)
                    assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
                    assert res['word_hits']==arm['heldout']['word_hits'] and res['bit_hits']==arm['heldout']['bit_hits'];err=abs(res['nll']-arm['heldout']['nll']);assert err<1e-12;max_nll=max(max_nll,err);count+=1
                if len(group['arms'])==4:assert effects(group['arms'],41300+i)==group['effects']
    print('Replayed',count,'trained arms and',fixed,'fixed-weight arms; max heldout NLL discrepancy',max_nll,'; exact paired bootstrap receipts')
if __name__=='__main__':main()
