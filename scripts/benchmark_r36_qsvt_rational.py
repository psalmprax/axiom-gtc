"""Verify retained degree-19 target polynomial with exact rational arithmetic."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from axiom_gtc.r36_qsvt_rational import prove_ridge_uniform
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'benchmarks/r36_qsvt'
def run():
    data=json.loads((FOLDER/'receipt.json').read_text())
    c=next(x['coefficients'] for x in data['results'] if x['degree']==19 and x['status']=='verified')
    proof=prove_ridge_uniform(c)
    bad=list(c);bad[1]+=.01
    negatives={}
    for name,p in [('perturbed_odd',bad),('even_parity',[.1]+c[1:]),('wrong_degree',c[:-1])]:
        try:prove_ridge_uniform(p)
        except ValueError:negatives[name]=True
        else:raise AssertionError(name)
    return dict(schema='axiom-gtc.r36-qsvt-rational-receipt.v1',
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip(),
                phase_receipt_sha256=hashlib.sha256((FOLDER/'receipt.json').read_bytes()).hexdigest(),
                protocol_sha256=hashlib.sha256((FOLDER/'rational_protocol.json').read_bytes()).hexdigest(),
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['src/axiom_gtc/r36_qsvt_rational.py','scripts/benchmark_r36_qsvt_rational.py','tests/test_r36_qsvt_rational.py']},
                proof=proof,negative_controls=negatives)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('choose new output')
    d=run()
    with a.out.open('x') as out:json.dump(d,out,indent=2,allow_nan=False);out.write('\n')
    print('proved uniform error <=',d['proof']['maximum_uniform_error_upper_decimal'])
