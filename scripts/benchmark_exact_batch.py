"""Reproduce the exact same-output comparison with original frozen frame."""
from pathlib import Path
import json
from statistics import median
from time import perf_counter
from axiom_gtc.exact_batch_readout import BatchFrameSimulator
from axiom_gtc.exact_frame_simulator import ExactFrameSimulator

ROOT=Path(__file__).resolve().parents[1]
def main():
    panel=json.loads((ROOT/'docs/evidence/virtual-frame-r2/frozen-panel.json').read_text())
    rows=[]
    for case in panel['rows']:
        a,b=[],[];reference=None;metrics=None
        for cls,times in [(ExactFrameSimulator,a),(BatchFrameSimulator,b)]:
            for _ in range(3):
                start=perf_counter();s=cls(case['n']).run(case['gates']);built=perf_counter()
                q=case['basis_indices']
                probs=s.basis_probabilities(q) if cls is BatchFrameSimulator else [s.basis_probability(i) for i in q]
                probed=perf_counter()
                times.append({'total_s':probed-start,'build_s':built-start,'query_s':probed-built})
                if reference is None:reference=probs
                assert probs==reference,case['id']
                if cls is BatchFrameSimulator:metrics=s.readout_metrics()
        row={'id':case['id'],'n':case['n'],'T':case['tcount'],'queries':len(reference),'exact_coefficients':[v.json() for v in reference],
             'old':a,'new':b,'query_speedup':median(x['query_s'] for x in a)/median(x['query_s'] for x in b),
             'total_speedup':median(x['total_s'] for x in a)/median(x['total_s'] for x in b),'chart':metrics}
        rows.append(row);print(row['id'],round(row['query_speedup'],1),round(row['total_speedup'],1),flush=True)
    (ROOT/'docs/evidence/virtual-frame-r2/batch-results.json').write_text(json.dumps({'scope':'three local in-process repetitions, medians; exact coefficients identical','rows':rows},indent=2)+'\n')

if __name__=='__main__':main()
