"""Conservative full-model pi shift gauge check on actual archived checkpoints."""
import argparse,gzip,json,hashlib,random
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from axiom_gtc.coherent_amplitude_phase_r33 import pauli_poly
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r33_coherent_residual import evaluate
from benchmark_r4_hybrid_lifetime import data,blocks,ROOT
from audit_r36_r33_fourier_invariants import expand,period_certificate

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    base=ROOT/'benchmarks/coherent_residual_r33';master=json.load(gzip.open(base/'adaptive.json.gz'));ds=[blocks(v) for v in data()[0]];rows=[]
    for panel in master['rows']:
        r=next(r for r in panel['arms'] if r['arm']=='quantum');edges=tuple(map(tuple,r['edges']));keys=tuple(map(tuple,r['keys']))
        allfreq=set()
        for key in keys:allfreq.update(expand(pauli_poly(key,edges))[0])
        cert=period_certificate(allfreq,2);rng=random.Random(36799)
        shifts=set()
        while len(shifts)<cert.support_size:
            shifts.add(tuple(map(int,cert.sample_character(rng))))
        p=base/'checkpoints/adaptive'/r['weights_file'];sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==r['weight_sha256']
        w=dict(np.load(p,allow_pickle=False));model=AnalyticTransformer(w,make_engine('quantum',keys,edges))
        # Recover each original shared-product monomial's parity over 16 angles.
        raw=model.engine.base.plan.plan;paths=[np.zeros(16,dtype=int)]
        for parent,var in raw.nodes:
            v=paths[parent].copy();v[var//2]^=1;paths.append(v)
        mon=np.array([paths[end] for end,j,c in raw.terms if c])
        baseline=model.forward(ds[1][0][:4]);items=[]
        for shift in sorted(shifts):
            s=np.array(shift);if_nonzero=bool(np.any(s))
            if not if_nonzero:continue
            base_cert=not np.any(mon@s%2)
            old=model.w['block2.ffn.circuit.theta'].copy();model.w['block2.ffn.circuit.theta']=old+np.pi*s
            err=float(np.max(abs(model.forward(ds[1][0][:4])-baseline)))
            item=dict(shift=list(shift),base_monomial_certificate=base_cert,max_96_logit_error=err)
            if base_cert:
                val,_=evaluate(model,ds[1]);te,_=evaluate(model,ds[2])
                assert abs(val['nll']-r['validation']['nll'])<1e-10 and abs(te['nll']-r['test']['nll'])<1e-10
                assert val['accuracy']==r['validation']['accuracy'] and te['accuracy']==r['test']['accuracy']
                item['full_replay']=dict(validation=val,test=te)
            model.w['block2.ffn.circuit.theta']=old
            items.append(item)
        rows.append(dict(folder=panel['folder'],weights_sha256=sha,residual_pi_periods=cert.support_size,
                         base_monomials=len(mon),joint_certified_periods=1+sum(x['base_monomial_certificate'] for x in items),shifts=items))
        print(rows[-1],flush=True)
    a.out.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
if __name__=="__main__":main()
