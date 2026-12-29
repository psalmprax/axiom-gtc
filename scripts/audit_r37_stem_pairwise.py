"""Descriptive posthoc paired differences on common-warm learned composition."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from benchmark_r37_stem_composition import ROOT,dataset,arrays,from_common,sha
from benchmark_r37_stem_learned_composition import kernel,composed_prob
from replay_r37_stem_depth3 import generate,labels,composed_prob as compose3
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args()
    base=ROOT/'benchmarks/r37_stem';panels=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))['rows']
    raw=dataset();depth2=raw[3];l2=arrays(depth2)[1][:,-1]-1;depth3=generate();l3=labels(depth3)-1
    rows=[]
    for i,panel in enumerate(panels):
        path=base/f'common-composed{i}';r=json.loads((path/'receipt.json').read_text())['rows'][0];pred={}
        for arm in r['arms']:
            p=path/arm['weights_file'];assert sha(p)==arm['weight_sha256'];m=from_common(panel,arm['arm'],r['discovery'])[0];m.w=dict(np.load(p,allow_pickle=False));table,p=kernel(m)
            pred[arm['arm']]=(composed_prob(table,p,depth2).argmax(1),compose3(table,p,depth3).argmax(1))
        for k,yy in enumerate((l2,l3)):
            qhit=pred['common-quantum-split'][k]==yy
            for other in ('common-classical-split','common-product-split'):
                ohit=pred[other][k]==yy;w=int(np.count_nonzero(qhit&~ohit));l=int(np.count_nonzero(ohit&~qhit))
                pv=float(binomtest(w,w+l,.5).pvalue) if w+l else 1.
                rows.append(dict(panel=i,depth=k+2,other=other,q_only_correct=w,other_only_correct=l,both_correct=int(np.count_nonzero(qhit&ohit)),neither_correct=int(np.count_nonzero(~qhit&~ohit)),paired_accuracy_difference=float(qhit.mean()-ohit.mean()),descriptive_p_value=pv))
    a.out.write_text(json.dumps(dict(scope='posthoc descriptive paired binomial test; repeated dataset across seeds; no multiple-test or family dependence correction; not a new preregistered significance claim',rows=rows),indent=2)+'\n')
    print(rows)
if __name__=='__main__':main()
