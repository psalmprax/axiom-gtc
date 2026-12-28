"""Independently verify and count signed chart gate-level QSP circuits."""
import argparse,hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
from axiom_gtc.r36_qsvt import coherent_extraction_matrix
from axiom_gtc.r36_qsvt_gates import signed_chart_values,synthesize_signed_chart,gate_counts,gate_matrix
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'benchmarks/r36_qsvt'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    data=json.loads((FOLDER/'receipt.json').read_text());rows=[]
    for degree in data['results']:
        if degree['status']!='verified':continue
        for r in degree['matrix_cases']:
            s=r['singular_values'];p=degree['phases'];vals=signed_chart_values(s)
            ref=coherent_extraction_matrix(np.diag(vals),p)
            base_w,base=synthesize_signed_chart(s,p);new_w,new=synthesize_signed_chart(s,p,factored=True)
            assert base_w==new_w
            ub,un=gate_matrix(base_w,base),gate_matrix(new_w,new)
            e0=float(np.max(abs(ub-ref)));e1=float(np.max(abs(un-ref)))
            assert max(e0,e1)<1e-10
            neg=gate_matrix(new_w,[g for g in new if g[0]!='Z'])
            eneg=float(np.max(abs(neg-ref)));assert eneg>0.1
            bc,nc=gate_counts(base),gate_counts(new)
            rows.append(dict(degree=degree['degree'],name=r['name'],wires=new_w,
                             baseline_counts=bc,factored_counts=nc,baseline_matrix_max_abs=e0,
                             factored_matrix_max_abs=e1,missing_sign_negative_max_abs=eneg,
                             candidate_admitted=nc.get('CNOT',0)<=bc.get('CNOT',0)))
    return dict(schema='axiom-gtc.r36-qsvt-gates-receipt.v1',
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                protocol_sha256=sha(FOLDER/'gate_protocol.json'),phase_receipt_sha256=sha(FOLDER/'receipt.json'),
                source_sha256={p:sha(ROOT/p) for p in ['src/axiom_gtc/r36_qsvt_gates.py','scripts/benchmark_r36_qsvt_gates.py','tests/test_r36_qsvt_gates.py']},
                rows=rows,scope='Actual all-to-all one-/two-qubit gate matrix simulation in signed eigenchart. External basis isometries, data loading, routing and noise excluded.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('choose new output')
    d=run()
    with a.out.open('x') as out:json.dump(d,out,indent=2,allow_nan=False);out.write('\n')
    print(len(d['rows']),'gate circuits verified')
