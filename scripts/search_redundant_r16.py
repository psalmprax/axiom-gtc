"""Joint redundant syndrome geometry search on the frozen sparse risk code."""
from pathlib import Path
import json,sys
from axiom_gtc.sparse_geometry_qec import *
from axiom_gtc.streamed_information_qec import exact_one_bounds
from benchmark_information_css_schedule_r10 import TRAIN,HOLD
from benchmark_sparse_geometry_r16 import code_for,original_rows
def main(root):
    root=Path(root);c,r=code_for(root,'risk');v=r['circuit_variants'][r['selected_variant']]
    m,ev=build_sparse_model(c,seeds=tuple(v['seeds']),axes=v['axes'])
    _,pool=richer_probe_pool(c,ev,original_rows(r),24)
    zz=[x for x in pool if x['axis']=='Z'];xx=[x for x in pool if x['axis']=='X']
    ref=exact_one_bounds(m.base,ev,m.probes,m.actions,m.decoder.one_table,TRAIN,[1e-4]*4)
    results=[]
    for name,rows,tail in [('z2',zz[:2],False),('z4',zz[:4],False),('balanced4',zz[:2]+xx[:2],False),
                           ('balanced8',zz[:4]+xx[:4],False),('tail-z2',zz[:2],True),('tail-z4',zz[:4],True)]:
        extra=[(i['axis'],i['row']) for i in rows];m,ev,response=build_redundant_model(c,extra,seeds=tuple(v['seeds']),axes=v['axes'],tail=tail)
        t=exact_one_bounds(m.base,ev,m.probes,m.actions,m.decoder.one_table,TRAIN,[1e-4]*4)
        scores=[q['upper']/r['upper'] for q,r in zip(t,ref)]
        # Measurement outcome parity-signature coverage (separate from
        # physical circuit reliability).
        columns=[sum(((x>>j)&1)<<i for i,x in enumerate(response.coefficients)) for j in range(52)]
        a={'name':name,'extras':extra,'tail':tail,'ticks':len(m.base.ticks),'cnot':m.base.counts['cnot'],
           'train':t,'score':max(scores),'primary_bits_covered':sum(bool(x) for x in columns),'distinct_nonzero_primary_signatures':len(set(columns)-{0})}
        results.append(a);print(a,flush=True)
    i=min(range(len(results)),key=lambda i:(results[i]['score'],results[i]['ticks']));a=results[i]
    m,ev,response=build_redundant_model(c,a['extras'],seeds=tuple(v['seeds']),axes=v['axes'],tail=a['tail'])
    a['holdout']=exact_one_bounds(m.base,ev,m.probes,m.actions,m.decoder.one_table,HOLD,[1e-4,1e-4,5e-4,1e-4])
    (root/'redundant-search.json').write_text(json.dumps({'schema':'axiom.r16.redundant-syndrome/v1','results':results,'selected':i,'reference_train':ref},indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
