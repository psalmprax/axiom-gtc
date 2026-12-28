"""Frozen actual R33 features: conservative symmetry admission and readout replay."""
import argparse,gzip,json,hashlib,time
from pathlib import Path
import numpy as np
from axiom_gtc.proof_guided_geometry import ProofGeometry
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from axiom_gtc.coherent_amplitude_phase_r33 import CoherentAmplitudeFeatures
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r33_coherent_residual import evaluate,ROOT
from benchmark_r4_hybrid_lifetime import data,blocks

def pauli(state,x,z):
    digits=np.indices(state.shape)
    sign=(-1.)**sum(digits[j] for j in range(8) if z>>j&1) if z else 1.
    transformed=state*sign*(1j**((x&z).bit_count()))
    for j in range(8):
        if x>>j&1:transformed=np.flip(transformed,axis=j)
    return float(np.vdot(state,transformed).real)

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    base=ROOT/'benchmarks/coherent_residual_r33';rows=[];ds=[blocks(v) for v in data()[0]]
    for panel in json.load(gzip.open(base/'adaptive.json.gz'))['rows']:
        r=next(r for r in panel['arms'] if r['arm']=='quantum')
        p=base/'checkpoints/adaptive'/r['weights_file'];sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==r['weight_sha256']
        w=dict(np.load(p,allow_pickle=False));keys=[tuple(v) for v in r['keys']];edges=[tuple(v) for v in r['edges']]
        m=AnalyticTransformer(w,make_engine('quantum',keys,edges))
        logits,cache=m.forward(ds[1][0][:1],training=True)
        hidden=cache[1][-1][-1][2];theta=w['block2.ffn.circuit.theta']
        feat=CoherentAmplitudeFeatures(keys,edges=edges);angles=feat.angles(hidden,theta)
        t=time.perf_counter();old=feat.features(hidden,theta);oldsec=time.perf_counter()-t
        allvals=[];dims=[];uniq=[];times=[]
        for row in angles:
            matrices=[]
            for b in row[:8]:
                c,s=np.cos(b/2),np.sin(b/2)
                matrices.append(np.diag(np.exp(1j*np.array([-b/2,b/2])))@np.array([[c,-s],[s,c]]))
            # Exact identical matrix bytes only; no approximate equality admission.
            groups={}
            for i,u in enumerate(matrices): groups.setdefault(u.tobytes(),[]).append(i)
            uniq.append(len(groups));g=ProofGeometry(8,2);t=time.perf_counter()
            for sites in groups.values():g.collective(sites,matrices[sites[0]])
            for angle,(l,k) in zip(row[8:],edges):
                g.phase((l,k),1,angle,-2*angle);g.state*=np.exp(-1j*angle/2)
            dense=g.amplitudes();allvals.append([pauli(dense,x,z) for x,z in keys]);times.append(time.perf_counter()-t);dims.append(g.state.size)
        err=float(np.max(abs(np.array(allvals)-old)));assert err<1e-10
        t=time.perf_counter();v,_=evaluate(m,ds[1]);test,_=evaluate(m,ds[2]);sec=time.perf_counter()-t
        assert abs(v['nll']-r['validation']['nll'])<1e-10 and abs(test['nll']-r['test']['nll'])<1e-10
        rows.append(dict(folder=panel['folder'],checkpoint_sha256=sha,unique_preparation_groups=uniq,final_dimension=dims,
                         tested_readouts=len(allvals)*len(keys),max_feature_error=err,incumbent_feature_seconds=oldsec,
                         occupation_feature_seconds=sum(times),validation=v,test=test,checkpoint_replay_seconds=sec))
        print(rows[-1],flush=True)
    a.out.write_text(json.dumps(dict(scope="frozen actual R33 adaptive quantum feature and full old-model checkpoint replay; no new model training",rows=rows),indent=2)+"\n")
if __name__=="__main__":main()
