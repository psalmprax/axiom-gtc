"""Matched legacy versus new exact query/sampling benchmarks, no physical claims."""
import json
from pathlib import Path
from time import perf_counter
from random import Random
from axiom_gtc.exact_frame_simulator import ExactFrameSimulator
from axiom_gtc.exact_component_readout import ComponentFrameSimulator
from axiom_gtc.exact_affine_sampling import AffineSampleFrameSimulator
from axiom_gtc.exact_factored_batch_readout import FactoredBatchFrameSimulator
ROOT=Path(__file__).resolve().parents[1]
def main():
    rows=[]
    for n in (64,128):
        gates=[['H',0]]+[['CX',0,i] for i in range(1,n)]+[['T',0]]
        row={'family':'phase-ghz','n':n,'shots':128}
        for cls,k in ((ExactFrameSimulator,'old'),(AffineSampleFrameSimulator,'new')):
            t=perf_counter();s=cls(n).run(gates);built=perf_counter()
            results=s.sample_z(128,seed=2027);done=perf_counter()
            assert set(results)=={0,(1<<n)-1}
            row[k]={'build_s':built-t,'sample_s':done-built,'total_s':done-t,'support_pass':len(results),'zero_count':results.count(0)}
            if k=='new':row[k]['sampling_chart']=s.sampling_metrics()
        row['sample_speedup']=row['old']['sample_s']/row['new']['sample_s'];rows.append(row);print(row,flush=True)
    for n in (64,128):
        # Phase Bell pairs are separated in physical order; query only admitted
        # exact nonzero-support rows from a deterministic random generator.
        gates=[['H',q] for q in range(n//2)]+[['CX',q,q+n//2] for q in range(n//2)]+[['T',q] for q in range(n//2)]
        rng=Random(6259+n);small=[rng.getrandbits(n//2) for _ in range(128)]
        indices=[v|(v<<(n//2)) for v in small]+[(v|(v<<(n//2)))^1 for v in small]
        row={'family':'phase-bell','n':n,'queries':len(indices)};reference=None
        for cls,k in ((ComponentFrameSimulator,'old'),(FactoredBatchFrameSimulator,'new')):
            t=perf_counter();s=cls(n).run(gates);built=perf_counter()
            probs=s.basis_probabilities(indices) if k=='new' else [s.basis_probability(i) for i in indices]
            done=perf_counter()
            if reference is None:reference=probs
            assert probs==reference
            row[k]={'build_s':built-t,'query_s':done-built,'total_s':done-t}
            if k=='new':row[k]['chart']=s.batch_readout_metrics()
        row['query_speedup']=row['old']['query_s']/row['new']['query_s'];rows.append(row);print(row,flush=True)
    (ROOT/'docs/evidence/virtual-frame-r2/affine-results.json').write_text(json.dumps({'scope':'one matched in-process wall sample; exact query coeffs and sampling support checks', 'rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
