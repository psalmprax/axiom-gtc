import json,time,hashlib
from pathlib import Path
from axiom_gtc.r38_intrinsic_projection import best_projection
from axiom_gtc.intrinsic_phase_rank import _odd_tensor,_basis
from axiom_gtc.verified_tensor_pair_elimination import restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_r38_collective_phase import ROOT,_SOURCE
d=json.loads(_SOURCE.read_text());e=json.loads((_SOURCE.parent/'external-fixed.json').read_text());out=[]
for row in d['rows']:
    ds=[row[k] for k in ('raw','projected') if row[k].get('status')=='verified'] or [e['rows'][row['index']]['axiom_r29']]
    r=min(ds,key=lambda r:r['t']);m=tuple(r['masks']);n=row['wires'];assert len(m)==row['best_t']
    if len(_basis(m))==len(_basis(t[2] for t in _odd_tensor(m))):continue
    t=time.perf_counter();v=best_projection(n,m);elapsed=time.perf_counter()-t
    restore_phase(n,tuple(('R',0,z,A.pi(1,4)) for z in m),v['masks'])
    out.append(dict(name=row['name'],r34=row['best_t'],alpha=row['alpha_no_gadget_t'],elapsed=elapsed,**v))
    print(row['name'],row['best_t'],v['canonical_t'],v['t'],v['checked'],v['exact'],flush=True)
(ROOT/'benchmarks/r38_intrinsic_projection_receipt.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(_SOURCE.read_bytes()).hexdigest(),rows=out),indent=2)+'\n')
