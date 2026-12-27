"""Frozen R1.2 source study, matched block-resynthesis candidate panels."""
import argparse
import json
from pathlib import Path
import statistics

from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
from axiom_gtc.axiom_ir_block_network import optimize_block
from axiom_gtc.axiom_ir_linear_network import pack_nonlinear

ROOT=Path(__file__).parents[1]
FOLDER=ROOT/'docs/evidence/axiom-ir-r1'
INPUTS={
    'gf12':'reference12-second-packed-mul.json',
    'gf24':'actual24-second-linear-mul.json'
}

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    results={}
    for name,file in INPUTS.items():
        r=json.loads((FOLDER/file).read_text());n=r['interface']['bank_width']
        packed,receipt=pack_nonlinear(r['gates'],'left')
        right,rr=pack_nonlinear(r['gates'],'right')
        # Exploratory panel: dose, choice of permutation, packing. The winning
        # direction left was selected before the fresh matched seed panel.
        exploratory=[];best=(len(r['gates']),None,None,None,None)
        for tag,gates,p,permute,trials in (
            ('identity8',r['gates'],{'direction':'none'},False,8),
            ('none12',r['gates'],{'direction':'none'},True,12),
            ('left12',packed,receipt,True,12),
            ('right12',right,rr,True,12),
        ):
            g,s=optimize_block(gates,n,seed=101,trials=trials,permute=permute)
            exploratory.append([tag,len(g),s['attempts']])
            if len(g)<best[0]:best=(len(g),tag,101,g,s)
        rows=[]
        for seed in range(102,106):
            row=[]
            for tag,gates,p,permute in (('left_identity',packed,receipt,False),('left_permuted',packed,receipt,True),('none_permuted',r['gates'],{'direction':'none'},True)):
                g,s=optimize_block(gates,n,seed=seed,trials=12,permute=permute)
                row.extend([len(g),s['attempts']])
                if len(g)<best[0]:best=(len(g),tag,seed,g,s)
            rows.append([seed,*row])
            print(name,rows[-1],flush=True)
        c,tag,seed,g,s=best
        report={
            'scope':'exact three-bank arbitrary-target kernel; separate exploratory seed101, paired fresh seeds102..105; no whole decoder claim',
            'source_file':file,'source_canonical_sha256':canonical_hash(r),'source_gates':len(r['gates']),
            'exploratory_schema':['policy','gates','attempts'],'exploratory':exploratory,
            'fresh_schema':['seed','left_identity_gates','attempts','left_permuted_gates','attempts','none_permuted_gates','attempts'],
            'fresh_seeds':rows,'fresh_trials_per_block_family':12,
            'fresh_medians':{p:statistics.median(x[i] for x in rows) for p,i in [('left_identity',1),('left_permuted',3),('none_permuted',5)]},
            'fresh_left_permuted_vs_left_identity':{
                'wins':sum(x[3]<x[1] for x in rows),'ties':sum(x[3]==x[1] for x in rows),'losses':sum(x[3]>x[1] for x in rows)},
            'best':[c,tag,seed],'packing':receipt,'right_packing':rr,
            'scope_limit':'candidate-count budgets match left identity/permuted; none/left distinct active regional counts. Search timings excluded; logical gate cost only.'
        }
        if g is not None:
            v={**r,'gates':g,'resources':gate_resources(g,3*n),
                'block_resynthesis':{'original_payload':file,'original_sha256':canonical_hash(r),'policy':tag,'search_seed':seed,'statistics':s}}
            payloadfile=f'{name}-block-mul.json'
            (out/payloadfile).write_text(json.dumps(v,separators=(',',':'))+'\n')
            report['selected_payload']=payloadfile;report['selected_payload_sha256']=canonical_hash(v)
        (out/f'{name}-block-benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
        results[name]=report
        print(name,'selected',report['best'],flush=True)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    run(a.output)
