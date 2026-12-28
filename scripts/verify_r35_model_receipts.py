"""Reopen all R35 model binaries, verify hashes and replay archived metrics."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from benchmark_r35_occupation_model import prepare,sha
from benchmark_r35_wider_corpus import arm_model,corpus
from benchmark_r35_modular_transfer import arrays,split
from benchmark_r33_coherent_residual import evaluate,ROOT
from benchmark_r4_hybrid_lifetime import data,blocks

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);q.add_argument("--corpus",type=Path,required=True);a=q.parse_args()
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    datasets={'model':[blocks(v) for v in data()[0]],'arithmetic':[arrays(v) for v in split()],'wider':corpus(a.corpus)[0]}
    rows=[]
    for kind,ds in datasets.items():
        for seed,panel in enumerate(master['rows']):
            path=ROOT/f'benchmarks/proof_geometry_r35_{kind}'/f'seed{seed}';receipt=json.loads((path/'receipt.json').read_text())
            wpath=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f"{panel['folder']}-wide-phase.npz"
            assert sha(wpath)==receipt['source_sha256'];w=dict(np.load(wpath,allow_pickle=False))
            for r in receipt['rows']:
                weights=path/r['weights_file'];assert sha(weights)==r['weight_sha256']
                m=(arm_model if kind=='wider' else prepare)(w,r['arm'],panel);m.w=dict(np.load(weights,allow_pickle=False))
                err=0
                for field,part in [('validation',ds[1]),('test',ds[2])]+([('unseen_modulus',ds[3])] if kind=='arithmetic' else []):
                    got,_=evaluate(m,part);ref=r[field];err=max(err,abs(got['nll']-ref['nll']))
                    assert got['targets']==ref['targets'] and got['accuracy']==ref['accuracy'] and err<1e-10
                rows.append(dict(kind=kind,seed=seed,arm=r['arm'],sha256=sha(weights),max_nll_error=err,accuracy_matches=True))
                print(kind,seed,r['arm'],err,flush=True)
    a.out.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
if __name__=="__main__":main()
