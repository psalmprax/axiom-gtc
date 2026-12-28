"""Actual-weight structured width scaling; no claim of general qubit simulation."""
from pathlib import Path
import argparse,hashlib,json,random,time,statistics
import numpy as np
from axiom_gtc.wide_phase_geometry_r32 import make_wide_plan,verify_scaled_identity,evaluate_reference
from axiom_gtc.factored_phase_graph_r32 import NativeFactoredPhase,polys_from_plan
from axiom_gtc.continuum_phase_features import WideContinuumPhaseFeatures
from axiom_gtc.causal_fusion_r32 import R32ContinuumCausalModel
from benchmark_r4_hybrid_lifetime import data,blocks,metrics
ROOT=Path(__file__).resolve().parents[1]
def err(a,b):return float(np.max(np.abs(a-b)))
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    lib=ROOT/'native/continuum_phase/bin/linux-x86_64';source=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'
    parts,_=data();vt,_,_=blocks(parts[1]);tx,ty,tm=blocks(parts[2]);rng=np.random.default_rng(81575);order=random.Random(2741)
    nlist=(64,128,256,512,1024,2048,4096);base,_=make_wide_plan(64);assert base.polynomials==polys_from_plan(WideContinuumPhaseFeatures().plan)
    plans={};engines={};setup={}
    for n in nlist:
        t=time.perf_counter();p,nu=make_wide_plan(n);verify_scaled_identity(base,p);engines[n]=NativeFactoredPhase(p,lib/'libphase_wide_r32.so',f'phase_wide_{n}_avx512');plans[n]=p;setup[n]=time.perf_counter()-t
    rows=[]
    for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
        path=source/f'{folder}-wide-phase.npz'
        model=R32ContinuumCausalModel(path,'wide-phase',lib/'libphase_factored_r32.so',route='factor_avx512',fusion='vector',fusion_library=lib/'libcausal_fusion_r32.so')
        _,aa=model.forward_with_angles(vt[:16]);u=rng.normal(size=(len(aa),23));reference=engines[64].evaluate(aa)
        stress=np.array([[0.]*16,[.01]*16,[.1]*16,[np.pi/2]*16,[np.pi]*16,[1.e-10]*16]+[list(v) for v in rng.uniform(-.3,.3,(64,16))]);up=rng.normal(size=(len(stress),23));checks={}
        for n in nlist:
            ref,rg=evaluate_reference(plans[n],aa,u);v,g=engines[n].evaluate(aa,u)
            ref2,rg2=evaluate_reference(plans[n],stress,up);v2,g2=engines[n].evaluate(stress,up)
            e=max(err(ref,v),err(ref2,v2));ge=max(err(rg,g),err(rg2,g2));assert e<1e-10 and ge<1e-8
            local=err(reference[:,:22],v[:,:22]);power=err(reference[:,22]**(n//64),v[:,22]);assert local<1e-12 and power<1e-10
            a0=engines[64].evaluate(stress);stress_power=err(a0[:,22]**(n//64),v2[:,22]);assert stress_power<1e-10
            checks[n]=dict(feature_error=e,gradient_error=ge,local_64_error=local,global_power_error=power,stress_power_error=stress_power,global_64_max_difference=err(reference[:,22],v[:,22]),stress_global_64_difference=err(a0[:,22],v2[:,22]))
        kt={n:[] for n in nlist};mt={n:[] for n in nlist};outs={}
        for _ in range(41):
            keys=list(nlist);order.shuffle(keys)
            for n in keys:
                t=time.perf_counter();engines[n].evaluate(aa,u);kt[n].append(time.perf_counter()-t)
        for _ in range(5):
            keys=list(nlist);order.shuffle(keys)
            for n in keys:
                model.plan=engines[n];t=time.perf_counter();v=np.concatenate([model(tx[i:i+32]) for i in range(0,len(tx),32)]);mt[n].append(time.perf_counter()-t);outs[n]=v
        for n in nlist:
            km=statistics.median(kt[n]);mm=statistics.median(mt[n]);checks[n].update(kernel_seconds=km,model_seconds=mm,setup_seconds=setup[n],model_logit_difference=err(outs[64],outs[n]),argmax_differences=int(np.count_nonzero(outs[64].argmax(-1)[tm]!=outs[n].argmax(-1)[tm])),metrics=metrics(outs[n],ty,tm),kernel_times=kt[n],model_times=mt[n])
        rows.append(dict(folder=folder,weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checks=checks));a.out.write_text(json.dumps({'scope':'two trained 64-wire checkpoints used unchanged at structured widths 64..4096; 22 observables mathematically identical; the global observable changes as a power; no retraining, physical or arbitrary-state claims','rows':rows},indent=2,allow_nan=False)+'\n')
        print(folder,[(n,round(checks[n]['kernel_seconds']*1e6,2),round(checks[n]['model_seconds'],4),checks[n]['argmax_differences'],checks[n]['metrics']['perplexity']) for n in nlist],flush=True)
if __name__=='__main__':main()
