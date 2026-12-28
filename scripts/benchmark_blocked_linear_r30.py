"""Independent Qiskit PMH comparison for exact relative linear charts."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
from qiskit.synthesis import synth_cnot_count_full_pmh,synth_cnot_depth_line_kms
from axiom_gtc.blocked_linear_chart_r30 import blocked_linear_chart,linear_chart_candidates,_depth
from axiom_gtc.affine_phase_network import _coord_solver

def run(n,seed):
    rr=random.Random(seed);a=[1<<i for i in range(n)];b=a.copy()
    for _ in range(n*10):
        c,t=rr.sample(range(n),2);a[t]^=a[c]
        c,t=rr.sample(range(n),2);b[t]^=b[c]
    t=time.perf_counter();options=linear_chart_candidates(a,b);ours_seconds=time.perf_counter()-t
    def verify(path):
        z=a.copy()
        for c,t in path:z[t]^=z[c]
        assert z==b
        return {'cx':len(path),'depth':_depth(path,n)}
    own={k:verify(p) for k,p in options.items()};solve=_coord_solver(a);relative=[solve(v) for v in b];target=np.array([[(v>>i)&1 for i in range(n)] for v in relative],dtype=bool)
    ext={};t=time.perf_counter()
    for w in (None,1,2,3,4,5,6,7,8,10,12):
        if w is not None and w>n:continue
        q=synth_cnot_count_full_pmh(target,section_size=w);path=tuple(tuple(q.find_bit(v).index for v in inst.qubits) for inst in q.data);ext[str(w)]=verify(path)
    q=synth_cnot_depth_line_kms(target);path=tuple(tuple(q.find_bit(v).index for v in inst.qubits) for inst in q.data);ext['KMS_line_depth']=verify(path)
    return {'wires':n,'old_gaussian':own['scalar'],'own_best':{m:min(v[m] for v in own.values()) for m in ('cx','depth')},'external_best':{m:min(v[m] for v in ext.values()) for m in ('cx','depth')},'own_routes':own,'external_routes':ext,'own_seconds':ours_seconds,'external_seconds':time.perf_counter()-t}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
    for n in (16,32,64,128,256):
        t=time.perf_counter();r=run(n,123871+n);rows.append(r);a.out.write_text(json.dumps({'scope':'relative invertible binary map, exact concrete row replay','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(n,r['old_gaussian'],r['own_best'],r['external_best'],round(time.perf_counter()-t,2),flush=True)
