"""Finite local shortest-path refinement of frozen R2 block winners.

The three direction alternatives are predeclared. No random training seeds;
a GL(k,2) BFS independently certifies every shortest local template.
"""
import argparse,json
from pathlib import Path
from axiom_gtc.axiom_ir_exact_small import optimize_exact_small,shortest_paths
from axiom_gtc.axiom_ir_linear_network import pack_nonlinear
from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r2'
OLD=ROOT/'docs/evidence/axiom-ir-r1'

def logical_depth(gates,width):
    """Fixed stream dependency depth (all shared wires serialize)."""
    d=[0]*width
    for _,*wires in gates:
        x=1+max(d[q] for q in wires)
        for q in wires:d[q]=x
    return max(d)

def run(name):
    f=f'{name}-block-mul.json';r=json.loads((FOLDER/f).read_text());n=r['interface']['bank_width']
    budget=12;rows=[];best=(len(r['gates']),None,None,None)
    for direction in ('none','left','right'):
        p,packing=pack_nonlinear(r['gates'],direction) if direction!='none' else (r['gates'],{'direction':'none','cx_crossings':0})
        g,s=optimize_exact_small(p,n,max_window=budget)
        rows.append({'direction':direction,'packing':packing,'gates':len(g),'depth':logical_depth(g,3*n),'statistics':s})
        if len(g)<best[0]:best=(len(g),direction,g,s)
    c,d,g,s=best
    report={
        'scope':'exact local shortest CX templates, support<=4, dynamic partition over <=12 successive CX in bank-separated regions; no global optimality',
        'source':f,'source_sha256':canonical_hash(r),'source_gates':len(r['gates']),'source_depth':logical_depth(r['gates'],3*n),
        'max_window':budget,'group_sizes':{str(k):len(shortest_paths(k)) for k in range(1,5)},
        'rows':rows,'best':[c,d]
    }
    if g is not None:
        v={**r,'gates':g,'resources':gate_resources(g,3*n),
           'small_exact_resynthesis':{'original_payload':f,'original_sha256':canonical_hash(r),'direction':d,'max_window':budget,'statistics':s}}
        path=FOLDER/f'{name}-exact-small-mul.json';path.write_text(json.dumps(v,separators=(',',':'))+'\n')
        report['selected_payload']=path.name;report['selected_payload_sha256']=canonical_hash(v)
    (FOLDER/f'{name}-exact-small-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print(name,report['best'],report.get('selected_payload_sha256'),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=['gf12','gf24']);args=p.parse_args();run(args.name)
