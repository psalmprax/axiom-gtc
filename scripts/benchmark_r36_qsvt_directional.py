"""Verify direction-specific positive chart circuit against actual matrix RHS."""
import argparse,hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
from axiom_gtc.r36_qsvt import SingularChart,dilation,chebyshev_action
from axiom_gtc.r36_qsvt_gates import (
    signed_chart_values,synthesize_signed_chart,synthesize_directional_chart,
    gate_counts,gate_matrix)
from benchmark_r36_qsvt import make_fixtures
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'benchmarks/r36_qsvt'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    data=json.loads((FOLDER/'receipt.json').read_text())
    fixtures=make_fixtures(json.loads((FOLDER/'protocol.json').read_text()));rows=[]
    for degree in data['results']:
        if degree['status']!='verified':continue
        for row,fixture in zip(degree['matrix_cases'],fixtures,strict=True):
            name,M,rhs,r,_=fixture
            assert name==row['name']
            chart=SingularChart.from_matrix(M,rank=r);p=degree['phases']
            vals=signed_chart_values(chart.singular);m=len(vals)//2
            n0,g0=synthesize_signed_chart(chart.singular,p)
            n1,g1=synthesize_directional_chart(chart.singular,p)
            s0=gate_matrix(n0,g0)[:2*m,:2*m]
            s1=gate_matrix(n1,g1)[:m,:m]
            ref=(s0[:m,:m]-s0[m:,m:])/2
            e0=float(np.max(abs(s1-ref))); assert e0<1e-10
            rhs=rhs/np.linalg.norm(rhs,axis=0);u=chart.left.T@rhs
            encoded=np.pad(u,((0,m-r),(0,0)))
            result=chart.right@(s1@encoded)[:r]
            H=dilation(M/chart.scale);v=np.vstack([rhs,np.zeros((M.shape[1],rhs.shape[1]))])
            expected=chebyshev_action(H,degree['coefficients'],v)[M.shape[0]:]
            e1=float(np.max(abs(result-expected)));assert e1<1e-10
            c0,c1=gate_counts(g0),gate_counts(g1)
            # Projection and success are reported for original normalized RHS.
            projection=np.linalg.norm(u,axis=0)**2
            selected=np.linalg.norm(result,axis=0)**2
            rows.append(dict(name=name,degree=degree['degree'],signed_total_wires=n0,
                    directional_total_wires=n1,signed_counts=c0,directional_counts=c1,
                    signed_selected_block_max_abs=e0,directional_rhs_max_abs=e1,
                    mean_input_chart_projection_probability=float(projection.mean()),
                    mean_selected_output_probability=float(selected.mean()),
                    candidate_admitted=c1.get('CNOT',0)<=c0.get('CNOT',0)))
    try:synthesize_directional_chart([.2,.7],[.12,.33,-.1])
    except ValueError:even_refused=True
    else:raise AssertionError('even phase degree should refuse')
    return dict(schema='axiom-gtc.r36-qsvt-directional-receipt.v1',
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip(),
                phase_receipt_sha256=sha(FOLDER/'receipt.json'),
                gate_receipt_sha256=sha(FOLDER/'gate_receipt.json'),protocol_sha256=sha(FOLDER/'directional_protocol.json'),
                source_sha256={p:sha(ROOT/p) for p in ['src/axiom_gtc/r36_qsvt_gates.py','scripts/benchmark_r36_qsvt_directional.py','tests/test_r36_qsvt_gates.py']},
                rows=rows,even_degree_negative_control_refused=even_refused,
                scope='Directional selected block only. Isometry loading/projection and hardware routing/noise not synthesized; no full-unitary equivalence or end-to-end LLM benefit.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('choose new output')
    d=run()
    with a.out.open('x') as out:json.dump(d,out,indent=2,allow_nan=False);out.write('\n')
    print(len(d['rows']),'directional gate actions verified')
