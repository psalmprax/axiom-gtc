"""Fresh paired-seed matrix resynthesis and cross-layer CX packing, GF24."""
import argparse
import json
from pathlib import Path
import statistics
from axiom_gtc.axiom_ir_linear_network import optimize,pack_nonlinear,commute_cancel
from axiom_gtc.axiom_ir_ff import gate_resources,canonical_hash

ROOT=Path(__file__).parents[1]

def run(output=None):
    p=ROOT/'docs/evidence/axiom-ir-r1/actual24-mul.json';r=json.loads(p.read_text());packed,a=pack_nonlinear(r['gates'],'left');right,b=pack_nonlinear(r['gates'],'right')
    assert tuple(map(tuple,r['gates']))==right
    reports={}
    for name,gates in [('linear',r['gates']),('packed-linear',packed)]:
        rows=[];best=(len(gates),None,None,None)
        for seed in range(64,72):
            g,s=optimize(gates,24,seed=seed,trials=8)
            rows.append([seed,len(g),sum(x['source']-x['selected'] for x in s['linear_regions']),s['commute_canceled']])
            if len(g)<best[0]:best=(len(g),seed,s,g)
        count,seed,s,g=best
        report={'scope':'actual recovered GF2^24 tensor/interface; fixed archived candidate; fresh deterministic seeds64..71; 8 orders/active bank; no decoder substitution','rows_schema':['seed','gates','linear_cx_saved','commuting_gate_ops_canceled'],'rows':rows,'trials_per_region':8,'seeds':8,'best':[count,seed],'median':statistics.median(x[1] for x in rows),'max':max(x[1] for x in rows),'raw_commute_canceled':commute_cancel(r['gates'])[1]}
        bound={'original_payload':p.name,'original_sha256':canonical_hash(r),'search_seed':seed,'trials_per_region':8,'stats':s}
        if name=='packed-linear':
            report.update({'packing':a,'right_control':b,'packed_only_commute_canceled':commute_cancel(packed)[1]});bound['packing']=a
        payload={**r,'gates':g,'resources':gate_resources(g,72),'linear_resynthesis':bound}
        reports[name]=report
        if output:
            output.mkdir(parents=True,exist_ok=True)
            (output/f'actual24-{name}-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
            (output/f'actual24-{name}-mul.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
    return reports

def run_second(output=None):
    p=ROOT/'docs/evidence/axiom-ir-r1/actual24-packed-linear-mul.json';r=json.loads(p.read_text())
    migrations={'none':(r['gates'],{'direction':'none','cx_crossings':0})}
    for d in ('right','left'):migrations[d]=pack_nonlinear(r['gates'],d)
    rows=[];best=(len(r['gates']),None,None,None,None)
    for seed in range(72,76):
        stats=[]
        for direction in ('none','right','left'):
            packed,a=migrations[direction];g,s=optimize(packed,24,seed=seed,trials=8);stats.append(len(g))
            if len(g)<best[0]:best=(len(g),direction,seed,s,g)
        rows.append([seed,*stats])
    c,d,seed,s,g=best
    v={**r,'gates':g,'resources':gate_resources(g,72),'linear_resynthesis':{'original_payload':p.name,'original_sha256':canonical_hash(r),'packing':migrations[d][1],'search_seed':seed,'trials_per_region':8,'stats':s}}
    report={'scope':'separate adaptive second-round experiment frozen first-round winner; seeds72..75, exact none/right/left controls at equal 8 orders/active bank; no decoder substitution','rows_schema':['seed','none_gates','right_gates','left_gates'],'rows':rows,'trials_per_region':8,'seeds':4,'best':[c,d,seed],'medians':[statistics.median(x[i] for x in rows) for i in range(1,4)],'packing':{d:v[1] for d,v in migrations.items()}}
    if output:
        output.mkdir(parents=True,exist_ok=True)
        (output/'actual24-second-linear-mul.json').write_text(json.dumps(v,separators=(',',':'))+'\n')
        (output/'actual24-second-linear-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--second',action='store_true');a=p.parse_args()
    print(json.dumps(run_second(a.output) if a.second else run(a.output),indent=2))
