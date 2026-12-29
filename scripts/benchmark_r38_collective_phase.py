"""Replay all frozen external R34 best certificates; compare equal work budgets."""
import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.verified_tensor_pair_elimination import pair_eliminate,restore_phase
from axiom_gtc.r38_collective_phase import optimize_collective
from axiom_gtc.r38_affine_flat import optimize_flats
from axiom_gtc.intrinsic_phase_rank import _odd_tensor
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
ROOT=Path(__file__).resolve().parents[1]
_SOURCE=ROOT/'benchmarks/external_tcount_review/results/pair.json'
def run(row):
    admitted=[row[k] for k in ('raw','projected') if row[k].get('status')=='verified']
    if not admitted:
        old=json.loads((_SOURCE.parent/'external-fixed.json').read_text())['rows'][row['index']]['axiom_r29']
        assert old['status']=='verified';admitted=[old]
    d=min(admitted,key=lambda x:x['t'])
    m=tuple(d['masks']);n=row['wires'];assert len(m)==row['best_t']
    p=tuple(('R',0,x,A.pi(1,4)) for x in m)
    out={k:row[k] for k in ('name','wires','alpha_no_gadget_t','best_t','tensor_sha256')}
    for k,f in [('old',lambda:pair_eliminate(n,m,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2)),('new',lambda:optimize_collective(n,m)),('flat',lambda:optimize_flats(n,m))]:
        a=time.perf_counter();r=f();t=time.perf_counter()-a
        assert _odd_tensor(r['masks'])==_odd_tensor(m)
        restore_phase(n,p,r['masks'])
        out[k]=dict(**r,elapsed=t,independent_full_phase=True)
    return out
if __name__=='__main__':
    d=json.loads(_SOURCE.read_text());out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,d['rows'])):
            out.append(r);print(i,r['name'],r['best_t'],r['old']['t'],r['new']['t'],r['flat']['t'],r['alpha_no_gadget_t'],round(r['old']['elapsed'],2),round(r['new']['elapsed'],2),flush=True)
            (ROOT/'benchmarks/r38_collective_phase_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(_SOURCE.read_bytes()).hexdigest(),scope='48 fixed external R34 best decompositions',rows=out),indent=2)+'\n')
