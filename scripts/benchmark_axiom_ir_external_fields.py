"""Read-only benchmark of two external finite-field ideas.

Does not import or execute external code. Requires local authorized copies of
repositories for source hashes and frozen constants. Every transformed tensor
is checked by GTC; selected circuits undergo the separate ANF tests.
"""
import argparse
import functools
import itertools
import hashlib
import json
import statistics
from pathlib import Path
from axiom_gtc.axiom_ir_crt import crt42
from axiom_gtc.axiom_ir_ff import multiply_xor
from axiom_gtc.omega_actual_tower import mul,powf,invcols,apply
from axiom_gtc.omega_dataflow_frames import compile_shared

ROOT=Path(__file__).parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def frames(n,terms):
    for policy in ('original','reverse','greedy','near'):
        for seed in range(8):
            yield len(compile_shared(n,n,terms,policy=policy,seed=seed)),policy,seed

def run(maricel,uncompute):
    maricel=Path(maricel);uncompute=Path(uncompute)
    fixture=json.loads((ROOT/'tests/fixtures/axiom_ir/field_interfaces.json').read_text())['reference12'];f=fixture['field'];T=fixture['source_tensor']; n=f['degree']; p=f['polynomial']
    source=uncompute/'tasks/dqi-reed-solomon'; data=source/'circuits/discovered/constants.json'; contract=source/'contract.json'
    ext=json.loads(contract.read_text())['gf_poly']; terms=[tuple(sum(1<<j for j in c) for c in r) for r in json.loads(data.read_text())['KT12']]
    try:multiply_xor(f,T,terms=terms)
    except ValueError: direct=False
    else:direct=True
    basis=[1<<i for i in range(n)]
    own=multiply_xor({**f,'polynomial':ext},[[mul(a,b,ext) for b in basis]for a in basis],terms=terms)
    roots=[a for a in range(1<<n) if not functools.reduce(lambda acc,i:mul(acc,a,p)^((ext>>i)&1),range(n,-1,-1),0)]
    unbest=None
    for a in roots:
        out=[powf(a,i,p) for i in range(n)];back=invcols(out)
        q=[(sum(((l&c).bit_count()&1)<<i for i,c in enumerate(back)),sum(((r&c).bit_count()&1)<<i for i,c in enumerate(back)),apply(out,o)) for l,r,o in terms]
        multiply_xor(f,T,terms=q)
        for cost,policy,seed in frames(n,q):
            key=cost,a,policy,seed
            if unbest is None or key<unbest:unbest=key
    crt_roots=[r for r in range(2,1<<n) if mul(r,r,p)==r^1];best=None; total=0
    def evaluate(r,w,chart):
        nonlocal best,total
        q=crt42(p,r,w,chart);total+=1
        # crt42's vector equation checks all 144 product pairs. Independent
        # typed adapter also verifies the selected candidate before lowering.
        for cost,policy,seed in frames(n,q):
            key=(cost,r,w,chart,policy,seed)
            if best is None or key<best:best=key
    for r in crt_roots:
        for w in range(2,66):
            evaluate(r,w,(0,1,2))
    for r,w in itertools.product(crt_roots,(2,3,4,5)):
        for chart in itertools.combinations(range(6),3):evaluate(r,w,chart)
    cost,r,w,chart,policy,seed=best
    chosen=multiply_xor(f,T,terms=crt42(p,r,w,chart),policy=policy,seed=seed)
    return {'uncompute':{'license':'Apache-2.0','source_contract_sha256':sha(contract),'source_terms_sha256':sha(data),'modulus':ext,
                        'direct_transfer_exact':direct,'native_reference_resources':own['resources'],'root_count':len(roots),'frame_trials':len(roots)*32,
                        'best_transferred':{'root':unbest[1],'policy':unbest[2],'seed':unbest[3],'gates':unbest[0], 'cx':unbest[0]-42,'ccx':42,'width':36}},
            'maricel':{'license':'MIT','source_sha256':sha(maricel/'dqi/gf4_mul.py'),'exact_chart_count':total,'frame_trials':total*32,
                       'selected':{'root':r,'generator':w,'quadratics':chart,'policy':policy,'seed':seed,'gates':cost}, 'resources':chosen['resources']},
            'incumbent':{'cx':449,'ccx':42,'width':36},'complete_decoder_emitted':False}, chosen

def holdout(current, prior):
    rows=[]
    for policy in ('original','reverse','greedy','near'):
        for seed in range(8,64):
            gates=[len(compile_shared(12,12,r['terms'],policy=policy,seed=seed)) for r in (current,prior)]
            rows.append([policy,seed,*gates])
    return {'scope':'holdout seed controls after chart selection; fixed two tensors, both 224 frame trials, not equal original chart discovery budgets','row_schema':['policy','seed','crt_gates','prior_projective_gates'],'rows':rows,
            'crt_best':min(x[2] for x in rows),'prior_best':min(x[3] for x in rows),
            'crt_median':statistics.median(x[2] for x in rows),'prior_median':statistics.median(x[3] for x in rows),
            'wins':sum(x[2]<x[3] for x in rows),'ties':sum(x[2]==x[3] for x in rows),'losses':sum(x[2]>x[3] for x in rows)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('maricel');p.add_argument('uncompute');p.add_argument('--receipt',type=Path);p.add_argument('--heldout',type=Path);a=p.parse_args()
    r,c=run(a.maricel,a.uncompute)
    if a.receipt:a.receipt.write_text(json.dumps(c,separators=(',',':'))+'\n')
    if a.heldout:
        prior=json.loads((ROOT/'docs/evidence/axiom-ir-r1/reference12-scientia-mul.json').read_text());a.heldout.write_text(json.dumps(holdout(c,prior),indent=2)+'\n')
    print(json.dumps(r,indent=2))
