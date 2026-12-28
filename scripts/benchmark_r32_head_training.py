"""Actual-weight frozen-trunk head training replay, not full-model training."""
from pathlib import Path
import argparse,json,random,time,statistics
import numpy as np
from axiom_gtc.continuum_phase_features import ContinuumPhaseFeatures,WideContinuumPhaseFeatures
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.factored_phase_graph_r32 import NativeFactoredPhase
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.continuum_causal_head import frozen_trunk,loss_grad
from benchmark_r4_hybrid_lifetime import data,blocks
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    lib=ROOT/'native/continuum_phase/bin/linux-x86_64';source=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide';parts,_=data();tx,ty,tm=blocks(parts[0]);vx,vy,vm=blocks(parts[1]);rng=np.random.default_rng(92173);order=random.Random(92173);rows=[]
    schedule=[rng.choice(len(tx)-1,16,replace=False) for _ in range(120)]
    for mode,ctor in [('phase',ContinuumPhaseFeatures),('wide-phase',WideContinuumPhaseFeatures)]:
        for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
            m=FrozenCausalModel.__new__(FrozenCausalModel);m.w=dict(np.load(source/f'{folder}-{mode}.npz',allow_pickle=False));w0={k:m.w['block2.ffn.'+v].astype(float) for k,v in [('wi','input.weight'),('bi','input.bias'),('theta','circuit.theta'),('wo','output.weight'),('bo','output.bias')]}
            # Common frozen trunk features, training split only; same batches.
            batches=[]
            for idx in schedule:
                x,z=frozen_trunk(m,tx[idx]);batches.append((x.reshape(-1,32),z.reshape(-1,32),ty[idx].ravel()))
            engines={}
            for name in ('R6-DAG','unrolled-SIMD','R32-factor-SIMD'):
                e=ctor();p=e.plan
                if name=='R6-DAG':e.plan=PhaseProductDAG(p,lib/'libphase_polynomial.so')
                else:e.plan=NativeFactoredPhase(p,lib/'libphase_factored_r32.so',f'phase_{"baseline" if name=="unrolled-SIMD" else "factor"}_{p.n}_avx512',baseline=name=='unrolled-SIMD')
                engines[name]=e
            def run(e):
                w={k:v.copy() for k,v in w0.items()};m1={k:np.zeros_like(v) for k,v in w.items()};m2={k:np.zeros_like(v) for k,v in w.items()};losses=[]
                t=time.perf_counter()
                for step,(x,z,y) in enumerate(batches,1):
                    loss,g=loss_grad(m,mode,e,w,x,z,y);losses.append(loss)
                    for k in w:
                        m1[k]=.9*m1[k]+.1*g[k];m2[k]=.999*m2[k]+.001*g[k]**2
                        w[k]-=.001*(m1[k]/(1-.9**step)/(np.sqrt(m2[k]/(1-.999**step))+1.e-8)+.01*w[k])
                return time.perf_counter()-t,w,np.array(losses)
            times={k:[] for k in engines};replays={}
            for _ in range(5):
                keys=list(engines);order.shuffle(keys)
                for k in keys:
                    t,w,loss=run(engines[k]);times[k].append(t);replays[k]=(w,loss)
            ref,loss0=replays['R6-DAG'];checks={}
            x,z=frozen_trunk(m,vx[:16]);x,z=x.reshape(-1,32),z.reshape(-1,32);y=vy[:16].ravel()
            for k,(w,loss) in replays.items():
                e=max(float(np.max(abs(w[j]-ref[j]))) for j in w);le=float(np.max(abs(loss-loss0)));assert e<1e-10 and le<1e-10
                val,_=loss_grad(m,mode,engines[k],w,x,z,y);checks[k]={'parameter_trajectory_terminal_error':e,'training_loss_error':le,'validation_nll':val,'median_seconds':statistics.median(times[k]),'times':times[k]}
            rows.append({'mode':mode,'folder':folder,'steps':120,'target_presentations':120*384,'checks':checks,'speedup':checks['R6-DAG']['median_seconds']/checks['R32-factor-SIMD']['median_seconds']})
            a.out.write_text(json.dumps({'scope':'120 matched AdamW head-only updates from actual R6 weights; precomputed frozen trunk; training targets only, no full-model training or quality claim','rows':rows},indent=2,allow_nan=False)+'\n');print(mode,folder,rows[-1]['speedup'],checks['R32-factor-SIMD']['parameter_trajectory_terminal_error'],flush=True)
if __name__=='__main__':main()
