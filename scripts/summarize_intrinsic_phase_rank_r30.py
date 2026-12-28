"""Reproducible summary of distinct rank/certificate/linear/whole-unitary panels."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'benchmarks/intrinsic_phase_rank_r30'
def read(name):return json.load(gzip.open(D/(name+'.json.gz'),'rt'))['rows']
def cmp(a,b):return 'win' if a<b else 'tie' if a==b else 'loss'
def tally(x):return dict(collections.Counter(x))
def stats(rows,field,metrics):
    out={}
    for m in metrics:
        vals=[r[field][m] if field else r[m] for r in rows];ext=[r for r in vals if r['external'] is not None]
        out[m]={'R29':sum(r['R29'] for r in vals),'R30':sum(r['R30'] for r in vals),'vs_R29':tally(cmp(r['R30'],r['R29']) for r in vals),'external_subset':{'cases':len(ext),'R29':sum(r['R29'] for r in ext),'R30':sum(r['R30'] for r in ext),'external':sum(r['external'] for r in ext),'outcomes':tally(cmp(r['R30'],r['external']) for r in ext)}}
    return out

def summarize():
    p=read('intrinsic');assert len(p)==18
    proof=read('proof-witnesses');assert len(proof)==18 and all(x['admitted']==r['intrinsic']['admitted'] for x,r in zip(proof,p));assert all(x.get('independent_replayed_tensor') for x in proof if x['admitted'])
    out={'scope':'exact physical parity-grammar proof, structured hidden subspaces; no arbitrary Clifford+T global or hardware advantage claim','intrinsic':{'cases':len(p),'certified':sum(r['intrinsic']['admitted'] for r in p),'methods':tally(r['intrinsic'].get('method','refused') for r in p),'metrics':stats(p,'metrics',('t','cx','depth')),'results':[{'wires':r['wires'],'kind':r['kind'],'proof':r['intrinsic'],'metrics':r['metrics'],'synthesis_seconds':r['synthesis_seconds'],'checks_per_route':r['input_checks_per_route'],'external_refused':r['refused']} for r in p]}}
    out['intrinsic']['concrete_input_receipts']=sum(r['input_checks_per_route']*sum(len(r[k]) for k in ('r29','r30','external')) for r in p)
    out['checker']=read('checker');out['linear']=read('linear');out['obstruction']=read('obstruction')
    replay=read('replay');assert len(replay)==24 and all(r['old_exact_t']==r['new_exact_t'] for r in replay);out['r29_replay']={'cases':24,'metrics':stats(replay,'metrics',('t','cx','depth')),'rank_optima_agree':24}
    inc=read('incumbents');out['ordinary_families']={'cases':len(inc),'metrics':stats(inc,None,('cx','depth')),'new_route_receipts':sum(len(r['new_routes']) for r in inc),'refused':sum(len(r['refused']) for r in inc)}
    sym=read('symplectic');out['symplectic']={'completed':len(sym),'planned':8,'uncompleted':'12-wire case stopped after comparison exceeded practical budget','metrics':stats(sym,None,('t','cx','depth')),'refused':sum(len(r['refused']) for r in sym)}
    out['observable_score']={'R29_frozen_strict':json.loads((ROOT/'benchmarks/topological_modular_r29/summary.json').read_text())['observable']['strict_score'],'R30':'not re-evaluated; no rating uplift claimed'}
    return out
if __name__=='__main__':print(json.dumps(summarize(),indent=2,allow_nan=False))
