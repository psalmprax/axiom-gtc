import json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from axiom_gtc.r38_neutral_geometry import escape_neutral
from benchmark_r38_collective_phase import ROOT,_SOURCE
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
def run(row):
    ds=[row[k] for k in ('raw','projected') if row[k].get('status')=='verified']
    if not ds:ds=[json.loads((_SOURCE.parent/'external-fixed.json').read_text())['rows'][row['index']]['axiom_r29']]
    r=min(ds,key=lambda r:r['t']);m=tuple(r['masks']);n=row['wires'];assert len(m)==row['best_t']
    t=time.perf_counter();out=escape_neutral(n,m);elapsed=time.perf_counter()-t
    restore_phase(n,tuple(('R',0,z,A.pi(1,4)) for z in m),out['masks'])
    return dict(name=row['name'],wires=n,r34=row['best_t'],alpha=row['alpha_no_gadget_t'],elapsed=elapsed,**out)
if __name__=='__main__':
    d=json.loads(_SOURCE.read_text());rows=[r for r in d['rows'] if r['best_t']>r['alpha_no_gadget_t']];out=[]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i,r in enumerate(ex.map(run,rows)):
            out.append(r);print(i,r['name'],r['r34'],r['t'],r['alpha'],r['neutral_proposals'],round(r['elapsed'],2),flush=True)
            (ROOT/'benchmarks/r38_neutral_phase_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(_SOURCE.read_bytes()).hexdigest(),scope='21 frozen R34 losing decompositions',rows=out),indent=2)+'\n')
