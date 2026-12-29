"""Reopen all R37 binaries; independently replay every recorded evaluation."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from benchmark_r37_stem_composition import ROOT,dataset,arrays,from_archived,from_common,eval_model,sha
from benchmark_r37_stem_learned_composition import kernel,evaluate_kernel,direct_binary
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args()
    base=ROOT/'benchmarks/r37_stem';panels=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))['rows']
    raw=dataset();ds=[arrays(q) for q in raw];rows=[]
    for panel_index,panel in enumerate(panels):
        for kind in ('panel','composed','common-composed'):
            path=base/f'{kind}{panel_index}';rec=json.loads((path/'receipt.json').read_text());rr=rec['rows'][0]
            assert rr['folder']==panel['folder']
            for row in rr['arms']:
                arm=row['arm'];checkpoint=path/row['weights_file'];assert sha(checkpoint)==row['weight_sha256']
                if arm.startswith('common-'):m,source,*_=from_common(panel,arm,rr['discovery'])
                else:m,source,*_=from_archived(panel,arm)
                assert sha(source)==row['source_sha256'];m.w=dict(np.load(checkpoint,allow_pickle=False));errs=[]
                if kind!='panel':
                    table,p=kernel(m);assert hashlib.sha256(table.astype('<f8').tobytes()).hexdigest()==row['kernel_sha256']
                for name,d,r in zip(('validation','test','ood'),ds[1:],raw[1:]):
                    if kind=='panel':got=eval_model(m,d,r)[0];targets=[(got,row[name])]
                    else:targets=[(evaluate_kernel(table,p,d,r)[0],row[name]['composed']),(direct_binary(m,d,r),row[name]['direct_binary'])]
                    for got,exp in targets:
                        assert got['targets']==exp['targets'] and got['accuracy']==exp['accuracy'] and got['families']==exp['families']
                        e=abs(got['nll']-exp['nll']);assert e<1e-12;errs.append(e)
                rows.append(dict(panel=panel_index,kind=kind,arm=arm,checkpoint_sha256=sha(checkpoint),max_nll_error=max(errs),all_family_accuracies_equal=True))
                a.out.write_text(json.dumps(dict(rows=rows),indent=2)+'\n');print('REPLAY',panel_index,kind,arm,max(errs),flush=True)
if __name__=='__main__':main()
