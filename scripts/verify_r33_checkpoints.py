"""Reopen every R33 trained checkpoint and reproduce archived validation/test."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from benchmark_r33_coherent_residual import make_arm,evaluate,ROOT,sha
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r33_adaptive_coherence import make as make_coherence
from benchmark_r4_hybrid_lifetime import data,blocks
def main():
    q=argparse.ArgumentParser();q.add_argument('--static',type=Path,required=True);q.add_argument('--adaptive',type=Path,required=True);q.add_argument('--coherence',type=Path,required=True);q.add_argument('--warm',type=Path,required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    ds=[blocks(v) for v in data()[0]];static={r['folder']:r for r in json.loads((a.static/'receipt.json').read_text())['rows']};results=[]
    for source,path in [('static',a.static),('adaptive',a.adaptive),('coherence',a.coherence),('warm',a.warm)]:
        for panel in json.loads((path/'receipt.json').read_text())['rows']:
            folder=panel['folder'];s=static[folder];w={k:v.astype(float) for k,v in np.load(ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz',allow_pickle=False).items()}
            for r in panel['arms']:
                p=path/r['weights_file'];assert sha(p)==r['weight_sha256'];weights=dict(np.load(p,allow_pickle=False))
                if source=='static':m=make_arm(w,r['arm'],s['discovery'],s['seed']);m.w=weights
                elif source=='adaptive':m=AnalyticTransformer(weights,make_engine(r['arm'],r['keys'],r['edges']))
                elif source=='coherence':m=make_coherence(w,s['discovery']['product'],r['arm']);m.w=weights
                else:m=AnalyticTransformer(weights)
                v,_=evaluate(m,ds[1]);t,_=evaluate(m,ds[2])
                err=max(abs(v['nll']-r['validation']['nll']),abs(t['nll']-r['test']['nll']))
                assert err<1e-10 and v['accuracy']==r['validation']['accuracy'] and t['accuracy']==r['test']['accuracy']
                results.append(dict(source=source,folder=folder,arm=r['arm'],weights_file=r['weights_file'],sha256=sha(p),val_nll_error=abs(v['nll']-r['validation']['nll']),test_nll_error=abs(t['nll']-r['test']['nll']),accuracy_match=True,targets=t['targets']))
                print(source,folder,r['arm'],err,flush=True)
    a.out.write_text(json.dumps({'scope':'full validation and test replay for all saved trained checkpoint controls','rows':results},indent=2)+'\n')
if __name__=='__main__':main()
