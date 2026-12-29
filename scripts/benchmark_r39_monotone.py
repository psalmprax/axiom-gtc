"""Fresh finite and integer algebra holdouts for monotone proof-guided search."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import factor_marginals,cached_shared_candidate_marginals,cost
from axiom_gtc.r39_proof_search import polynomial_cost
from benchmark_r39_witness_search import generate_cases,run_case,aggregate
from benchmark_r39_polynomial_discovery import generate as generate_poly,project,mul_kernel,run as run_poly,summarize
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel

def comparison(c,scores,run,costfn):
    r={}
    for b in (3,10):
        a=run(c,scores,'static',b);z=run(c,scores,'monotone',b)
        assert a['accepted'] is None or z['accepted'] is not None
        assert z['saved']>=a['saved']
        if z['pool_minimum']:
            assert c['costs'][z['accepted']]==min(v for v,ok in zip(c['costs'],c['truth']) if ok)
        r[f'static_{b}']=a;r[f'monotone_{b}']=z
    return r
def summarize_comp(rows,summaryfn):
    return {name:{**summaryfn([r[name] for r in rows]),'pool_minima':sum(r[name].get('pool_minimum',False) for r in rows)} for name in rows[0]}
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args()
    groups=[('finite',generate_cases(39007),run_case,cost,aggregate),('polynomial',generate_poly(39008),run_poly,polynomial_cost,summarize)]
    result={'groups':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for name,cases,run,costfn,summ in groups:
        rows=[comparison(c,c['sample_distance'] if name=='finite' else c['distance'],run,costfn) for c in cases]
        g={'name':name,'case_count':len(cases),'candidate_count':sum(len(c['candidates']) for c in cases),'attainable_cases':sum(any(c['truth']) for c in cases),
          'cases':[{'e':c['e'],'sample':c['sample'].tolist(),'candidate_sha256':hashlib.sha256(json.dumps(c['candidates'],separators=(',',':')).encode()).hexdigest(),'true':sum(c['truth']),'candidate_count':len(c['candidates'])} for c in cases],
          'exact_sample':{'summary':summarize_comp(rows,summ),'rows':rows},'panels':[]};result['groups'].append(g);print(name,'CONTROL',g['exact_sample']['summary'],flush=True)
        for i in range(2):
            source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';orig=json.loads((source/'receipt.json').read_text())['rows'][0]
            panel={'panel':i,'arms':[]};g['panels'].append(panel)
            for arm in orig['arms']:
                w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],orig['discovery'])[0]
                m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
                if name=='polynomial':k=mul_kernel(k)
                rows=[];t0=time.perf_counter()
                for c in cases:
                    e=c['e'] if name=='finite' else project(c['e']);cs=c['candidates'] if name=='finite' else list(map(project,c['candidates']));sample=c['sample']%8
                    v=factor_marginals(e,sample,k);ps=cached_shared_candidate_marginals(cs,sample,k)
                    scores=[float(.5*np.abs(v-p).sum(1).mean()) for p in ps];rows.append(comparison(c,scores,run,costfn))
                rr={'arm':arm['arm'],'weight_sha256':sha(w),'elapsed':time.perf_counter()-t0,'summary':summarize_comp(rows,summ),'rows':rows};panel['arms'].append(rr)
                print(name,i,arm['arm'],rr['summary'],flush=True)
                a.out.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
