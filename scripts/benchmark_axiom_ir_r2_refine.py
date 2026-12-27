"""One prebounded adaptive resynthesis round after the R2 exact-small winners.

Seed110, equal 8 trials per block/duality, then exact local template pass.
This is selection-only (adaptive search), not a new held-out robustness panel.
"""
import json
from pathlib import Path
from axiom_gtc.axiom_ir_linear_network import pack_nonlinear
from axiom_gtc.axiom_ir_block_network import optimize_block
from axiom_gtc.axiom_ir_exact_small import optimize_exact_small
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
from benchmark_axiom_ir_exact_small import logical_depth

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2'

def run(name):
    f=f'{name}-exact-small-mul.json';r=json.loads((FOLDER/f).read_text());n=r['interface']['bank_width']
    rows=[];best=(len(r['gates']),None,None,None,None)
    for direction in ('left','right','none'):
        p,pck=pack_nonlinear(r['gates'],direction) if direction!='none' else (r['gates'],{'direction':'none','cx_crossings':0})
        g,b=optimize_block(p,n,seed=110,trials=8,permute=True)
        h,s=optimize_exact_small(g,n,max_window=12)
        rows.append({'direction':direction,'packing':pck,'block_gates':len(g),'block_attempts':b['attempts'],'post_template_gates':len(h),'logical_depth':logical_depth(h,3*n),'template_statistics':s})
        if len(h)<best[0]:best=(len(h),direction,h,b,s)
    c,d,h,b,s=best
    report={'scope':'separate adaptive selection-only pass on exact-small winner; seed110, 8 orders/active block/duality, 12-edge bounded templates; matched directional candidates',
            'source':f,'source_sha256':canonical_hash(r),'source_gates':len(r['gates']),'source_depth':logical_depth(r['gates'],3*n),'rows':rows,'best':[c,d]}
    if h is not None:
        v={**r,'gates':h,'resources':gate_resources(h,3*n),
           'r2_adaptive_refine':{'original_payload':f,'original_sha256':canonical_hash(r),'direction':d,'seed':110,'trials':8,'block_stats':b,'template_stats':s}}
        path=FOLDER/f'{name}-r2-final-mul.json';path.write_text(json.dumps(v,separators=(',',':'))+'\n')
        report['selected_payload']=path.name;report['selected_payload_sha256']=canonical_hash(v)
    (FOLDER/f'{name}-r2-final-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print(name,report['best'],report.get('selected_payload_sha256'),flush=True)

if __name__=='__main__':
    for name in ('gf12','gf24'):run(name)
