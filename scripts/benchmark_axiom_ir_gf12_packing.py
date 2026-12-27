"""Bounded paired GF12 packing/resynthesis on frozen 433 and 428 winners."""
import argparse
import json
from pathlib import Path
import statistics
from axiom_gtc.axiom_ir_linear_network import optimize,pack_nonlinear,commute_cancel
from axiom_gtc.axiom_ir_ff import gate_resources,canonical_hash

ROOT=Path(__file__).parents[1]

def run(second=False,output=None):
    folder=ROOT/'docs/evidence/axiom-ir-r1'
    f='reference12-packed-linear-mul.json' if second else 'reference12-scientia-linear-mul.json'
    r=json.loads((folder/f).read_text());migrations={'none':(r['gates'],{'direction':'none','cx_crossings':0})}
    for d in ('right','left'):migrations[d]=pack_nonlinear(r['gates'],d)
    rows=[];best=(len(r['gates']),None,None,None,None);seeds=range(84,88) if second else range(76,84)
    for seed in seeds:
        stats=[]
        for direction in ('none','right','left'):
            p,a=migrations[direction];g,s=optimize(p,12,seed=seed,trials=8);stats.append(len(g))
            if len(g)<best[0]:best=(len(g),direction,seed,s,g)
        rows.append([seed,*stats])
    c,d,seed,s,g=best
    report={'scope':'separate adaptive GF4096 frozen source; exact none/right/left controls at equal 8 orders/active bank; no decoder substitution','rows_schema':['seed','none_gates','right_gates','left_gates'],'rows':rows,'trials_per_region':8,'seeds':len(seeds),'best':[c,d,seed],'medians':[statistics.median(x[i] for x in rows) for i in range(1,4)],'packing':{d:v[1] for d,v in migrations.items()},'raw_commute_canceled':commute_cancel(r['gates'])[1]}
    if output:
        output.mkdir(parents=True,exist_ok=True)
        name='reference12-second-packed' if second else 'reference12-packed-linear'
        (output/f'{name}-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
        if d is not None:
            v={**r,'gates':g,'resources':gate_resources(g,36),'linear_resynthesis':{'original_payload':f,'original_sha256':canonical_hash(r),'packing':migrations[d][1],'search_seed':seed,'trials_per_region':8,'stats':s}}
            (output/f'{name}-mul.json').write_text(json.dumps(v,separators=(',',':'))+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--second',action='store_true');a=p.parse_args()
    print(json.dumps(run(a.second,a.output),indent=2))
