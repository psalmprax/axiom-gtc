"""Complete-grammar matched speed and correctness comparison."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import *
from benchmark_r38_shared_geometry import generate,DOMAIN
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    cases=generate()[::4];result={'cases':[0,4,8,12,16,20],'rows':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            for ci,c in zip(result['cases'],cases):
                px=DOMAIN[c['proposal_ids']];cs=c['candidates'];s=time.perf_counter();v=list(cached_shared_candidate_marginals(cs,px,k));cache_t=time.perf_counter()-s
                s=time.perf_counter();u=list(shared_candidate_marginals(cs,px,k));shared_t=time.perf_counter()-s
                s=time.perf_counter();z=[factor_marginals(e,px,k) for e in cs];separate_t=time.perf_counter()-s
                err=max(float(np.max(abs(a-b))) for a,b in zip(v,z));err2=max(float(np.max(abs(a-b))) for a,b in zip(u,z));assert max(err,err2)<1e-11
                row={'panel':i,'arm':arm['arm'],'weight_sha256':sha(w),'case':ci,'candidates':len(cs),'cached_seconds':cache_t,'shared_seconds':shared_t,'separate_seconds':separate_t,'speedup':separate_t/cache_t,'cached_vs_shared':shared_t/cache_t,'max_error':max(err,err2)}
                result['rows'].append(row);print(row,flush=True)
                a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
