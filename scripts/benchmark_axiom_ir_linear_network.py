"""Equal-budget linear-network resynthesis on exact frozen GF4096 candidates."""
import argparse
import json
from pathlib import Path
import statistics
from axiom_gtc.axiom_ir_linear_network import optimize
from axiom_gtc.axiom_ir_ff import gate_resources, canonical_hash

ROOT=Path(__file__).parents[1]

def run(folder,output=None):
    files=['reference12-crt-mul.json','reference12-scientia-mul.json']
    inputs=[json.loads((folder/f).read_text()) for f in files]
    rows=[];best=[(len(v['gates']),None,None,None) for v in inputs]
    for seed in range(16):
        stats=[]
        for i,v in enumerate(inputs):
            gates,s=optimize(v['gates'],12,seed=seed,trials=16)
            stats.append(len(gates))
            if len(gates)<best[i][0]:best[i]=(len(gates),seed,s,gates)
        rows.append([seed,*stats])
    if output:
        output.mkdir(parents=True,exist_ok=True)
        for i,(c,seed,s,gates) in enumerate(best):
            v=inputs[i]
            v={**v,'gates':gates,'resources':gate_resources(gates,36),'linear_resynthesis':{'original_payload':files[i],'original_sha256':canonical_hash(inputs[i]),'search_seed':seed,'trials_per_region':16,'stats':s}}
            (output/f'reference12-{("crt","scientia")[i]}-linear-mul.json').write_text(json.dumps(v,separators=(',',':'))+'\n')
    return {'scope':'equal search budget, fixed exact field tensors and fixed 479/491 source circuits; no CCX or scratch changes','rows_schema':['seed','crt_gates','prior_projective_gates'],'rows':rows,'trials_per_region':16,'seeds':16,'best':[(x[0],x[1])for x in best],'median':[statistics.median(r[i+1] for r in rows) for i in range(2)],'max':[max(r[i+1] for r in rows)for i in range(2)],'crt_wins':sum(r[1]<r[2] for r in rows),'ties':sum(r[1]==r[2] for r in rows),'prior_wins':sum(r[2]<r[1] for r in rows)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args()
    print(json.dumps(run(ROOT/'docs/evidence/axiom-ir-r1',a.output),indent=2))
